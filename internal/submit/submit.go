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

// HTTPError is a non-201 answer: Code is the HTTP status, Detail the
// platform's message when it sent one.
type HTTPError struct {
	Code   int
	Detail string
}

func (e *HTTPError) Error() string {
	if e.Detail == "" {
		return fmt.Sprintf("the platform answered HTTP %d", e.Code)
	}
	return fmt.Sprintf("%s (HTTP %d)", e.Detail, e.Code)
}

// Client posts result files. HTTP defaults to a client with a 60 s timeout
// that never follows redirects.
type Client struct {
	BaseURL string
	Key     string
	HTTP    *http.Client
}

// noRedirects stops the client at a redirect. Go forwards custom headers such
// as X-Admin-Key when it follows one, which could send the key to another
// host or over plain http://.
func noRedirects(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// Send posts one file's bytes unchanged, named name.
func (c Client) Send(ctx context.Context, name string, body []byte) (Outcome, error) {
	u := strings.TrimRight(c.BaseURL, "/") + "/submissions?filename=" + url.QueryEscape(name)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, bytes.NewReader(body))
	if err != nil {
		return Outcome{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Admin-Key", c.Key)
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second, CheckRedirect: noRedirects}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return Outcome{}, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return Outcome{}, err
	}
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		return Outcome{}, &HTTPError{Code: resp.StatusCode, Detail: fmt.Sprintf(
			"the platform redirected to %s; use that address with --url or ISOMETRON_API_URL", resp.Header.Get("Location"))}
	}
	if resp.StatusCode != http.StatusCreated {
		return Outcome{}, &HTTPError{Code: resp.StatusCode, Detail: detail(b)}
	}
	var out Outcome
	if err := json.Unmarshal(b, &out); err != nil {
		return Outcome{}, fmt.Errorf("the platform's answer isn't the expected JSON: %w", err)
	}
	return out, nil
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
		return nil, errors.New("is a folder")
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
// in name order. Other paths pass through unchanged for CheckFile.
func ExpandPaths(args []string) ([]string, error) {
	var out []string
	for _, a := range args {
		st, err := os.Stat(a)
		if err != nil || !st.IsDir() {
			out = append(out, a)
			continue
		}
		entries, err := os.ReadDir(a) // sorted by name
		if err != nil {
			return nil, err
		}
		n := len(out)
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
				out = append(out, filepath.Join(a, e.Name()))
			}
		}
		if len(out) == n {
			return nil, fmt.Errorf("no .json files in %s", a)
		}
	}
	return out, nil
}

// CheckURL accepts https:// addresses, and http:// only for this machine, so
// the admin key is never sent unencrypted across a network.
func CheckURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Hostname() == "" {
		return fmt.Errorf("%s isn't a web address (use https://…)", raw)
	}
	if u.Scheme == "http" && !isLoopback(u.Hostname()) {
		return fmt.Errorf("Use https:// so the key isn't sent unencrypted (http:// is only allowed for this machine): %s", raw)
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
