// Package submit sends result files to the Isometron platform's
// POST /submissions endpoint. It prints nothing; the command does.
package submit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// MaxBytes is the platform's limit for one result file.
const MaxBytes = 5 << 20

// Outcome is the platform's answer for one file. Status is "published",
// "needs_review", "rejected" or "duplicate".
type Outcome struct {
	ID      int      `json:"id"`
	Status  string   `json:"status"`
	Reasons []string `json:"reasons"`
	Errors  []string `json:"errors"`
	RunID   *int     `json:"run_id"`
}

// HTTPError is an answer the platform didn't mean as success: Code is the
// HTTP status, Detail the platform's message, ErrCode its machine-readable
// code ("token_expired", …) when it sent one.
type HTTPError struct {
	Code    int
	Detail  string
	ErrCode string
}

func (e *HTTPError) Error() string {
	if e.Detail == "" {
		return fmt.Sprintf("the platform answered HTTP %d", e.Code)
	}
	return fmt.Sprintf("%s (HTTP %d)", e.Detail, e.Code)
}

// Client talks to the platform. Token (an Isometron API token) is sent as
// Authorization: Bearer; Key (the admin key) only when there is no Token.
// HTTP defaults to a client with a 60 s timeout that never follows redirects.
type Client struct {
	BaseURL string
	Token   string
	Key     string
	HTTP    *http.Client
}

// Me is who a token belongs to (GET /me).
type Me struct {
	Login   string `json:"login"`
	Name    string `json:"name"`
	Tier    string `json:"tier"`
	IsAdmin bool   `json:"is_admin"`
}

// noRedirects stops the client at a redirect. Go forwards custom headers such
// as X-Admin-Key when it follows one, which could send the key to another
// host or over plain http://.
func noRedirects(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// do sends one request and returns the body of an answer with status want.
// Any other answer is an *HTTPError; a redirect is never followed.
func (c Client) do(ctx context.Context, method, path, contentType string, body []byte, want int) ([]byte, error) {
	u := strings.TrimRight(c.BaseURL, "/") + path
	var rd io.Reader
	if body != nil {
		rd = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, u, rd)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	} else if c.Key != "" {
		req.Header.Set("X-Admin-Key", c.Key)
	}
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second, CheckRedirect: noRedirects}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		return nil, &HTTPError{Code: resp.StatusCode, Detail: fmt.Sprintf(
			"the platform redirected to %s; use that address with --url or ISOMETRON_API_URL", resp.Header.Get("Location"))}
	}
	if resp.StatusCode != want {
		return nil, &HTTPError{Code: resp.StatusCode, Detail: detail(b), ErrCode: errCode(b)}
	}
	return b, nil
}

// Send posts one file's bytes unchanged, named name.
func (c Client) Send(ctx context.Context, name string, body []byte) (Outcome, error) {
	b, err := c.do(ctx, http.MethodPost, "/submissions?filename="+url.QueryEscape(name), "application/json", body, http.StatusCreated)
	if err != nil {
		return Outcome{}, err
	}
	var out Outcome
	if err := json.Unmarshal(b, &out); err != nil {
		return Outcome{}, fmt.Errorf("the platform's answer isn't the expected JSON: %w", err)
	}
	return out, nil
}

// CLIConfig asks which GitHub app this platform trusts for CLI sign-in.
func (c Client) CLIConfig(ctx context.Context) (string, error) {
	b, err := c.do(ctx, http.MethodGet, "/auth/cli/config", "", nil, http.StatusOK)
	if err != nil {
		return "", err
	}
	var a struct {
		ClientID string `json:"github_client_id"`
	}
	if err := json.Unmarshal(b, &a); err != nil || a.ClientID == "" {
		return "", errors.New("the platform's sign-in settings are incomplete (no GitHub client ID)")
	}
	return a.ClientID, nil
}

// ExchangeGitHub trades a device-flow GitHub token for an Isometron token.
// The GitHub token goes to the platform only, in this one request.
func (c Client) ExchangeGitHub(ctx context.Context, githubToken, name string) (token, login string, err error) {
	body, _ := json.Marshal(map[string]string{"github_token": githubToken, "name": name})
	b, err := c.do(ctx, http.MethodPost, "/auth/cli", "application/json", body, http.StatusOK)
	if err != nil {
		return "", "", err
	}
	var a struct {
		Token string `json:"token"`
		Login string `json:"login"`
	}
	if err := json.Unmarshal(b, &a); err != nil || a.Token == "" {
		return "", "", errors.New("the platform's answer had no token")
	}
	return a.Token, a.Login, nil
}

// Me asks who the token belongs to.
func (c Client) Me(ctx context.Context) (Me, error) {
	b, err := c.do(ctx, http.MethodGet, "/me", "", nil, http.StatusOK)
	if err != nil {
		return Me{}, err
	}
	var m Me
	if err := json.Unmarshal(b, &m); err != nil {
		return Me{}, fmt.Errorf("the platform's answer isn't the expected JSON: %w", err)
	}
	return m, nil
}

// RevokeToken revokes the token this client sends (isometron logout).
func (c Client) RevokeToken(ctx context.Context) error {
	_, err := c.do(ctx, http.MethodDelete, "/me/token", "", nil, http.StatusNoContent)
	return err
}

// errCode is the platform's {"code": "..."} on a refusal, or "".
func errCode(b []byte) string {
	var d struct {
		Code string `json:"code"`
	}
	if json.Unmarshal(b, &d) == nil {
		return d.Code
	}
	return ""
}

// detail is FastAPI's {"detail": "..."} message, or a short piece of the body.
func detail(b []byte) string {
	var d struct {
		Detail any `json:"detail"`
	}
	if json.Unmarshal(b, &d) == nil {
		if s, ok := d.Detail.(string); ok {
			return s
		}
	}
	s := strings.TrimSpace(string(b))
	if r := []rune(s); len(r) > 200 {
		s = string(r[:200]) + "…"
	}
	return s
}

// CheckFile reads a result file, refusing what the platform would refuse or
// what can't be a result file, so it isn't sent.
func CheckFile(path string) ([]byte, error) {
	st, err := os.Stat(path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return nil, errors.New("no such file")
	case err != nil:
		return nil, err
	case st.IsDir():
		if _, err := os.ReadDir(path); err != nil {
			var pe *fs.PathError
			if errors.As(err, &pe) {
				err = pe.Err // the folder's name is already on the line
			}
			return nil, fmt.Errorf("can't read this folder: %w", err)
		}
		if len(resultFiles(path)) == 0 {
			return nil, errors.New("no result files in this folder")
		}
		return nil, errors.New("is a folder")
	case !st.Mode().IsRegular():
		// A pipe or device (/dev/zero) could block or never end.
		return nil, errors.New("isn't a regular file")
	case st.Size() > MaxBytes:
		return nil, fmt.Errorf("%.1f MB is over the platform's 5 MB limit", float64(st.Size())/(1<<20))
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if !json.Valid(b) {
		return nil, errors.New("isn't a JSON result file")
	}
	return b, nil
}

// ExpandPaths replaces each folder with the .json files directly inside it,
// in name order. Other paths pass through unchanged for CheckFile, and so does
// a folder with no result files (or one that can't be read): CheckFile then
// says why on that item's own line, and the other files are still sent.
func ExpandPaths(args []string) []string {
	var out []string
	for _, a := range args {
		files := resultFiles(a)
		if len(files) == 0 {
			out = append(out, a)
			continue
		}
		out = append(out, files...)
	}
	return out
}

// resultFiles lists the .json files directly inside dir, in name order; nil
// when dir isn't a readable folder or has none.
func resultFiles(dir string) []string {
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		return nil
	}
	entries, err := os.ReadDir(dir) // sorted by name
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
			out = append(out, filepath.Join(dir, e.Name()))
		}
	}
	return out
}

// CheckURL accepts https:// addresses, and http:// only for this machine, so
// the admin key is never sent unencrypted across a network.
func CheckURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Hostname() == "" {
		return fmt.Errorf("%s isn't a web address (use https://…)", raw)
	}
	if u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.Contains(raw, "#") {
		return fmt.Errorf("Use just the platform's address, like https://isometron.example (not %s)", raw)
	}
	if u.Scheme == "http" && !isLoopback(u.Hostname()) {
		return fmt.Errorf("Use https:// so your sign-in isn't sent unencrypted (http:// is only allowed for this machine): %s", raw)
	}
	return nil
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
