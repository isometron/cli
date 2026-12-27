package submit

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
)

func TestSendPostsRawJSONWithKey(t *testing.T) {
	body := []byte(`{"schema_version":"0.1"}`)
	var got struct {
		method, path, key, name, ctype string
		body                           []byte
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got.method, got.path = r.Method, r.URL.Path
		got.key, got.ctype = r.Header.Get("X-Admin-Key"), r.Header.Get("Content-Type")
		got.name = r.URL.Query().Get("filename")
		got.body, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusCreated)
		io.WriteString(w, `{"id":7,"status":"published","reasons":[],"errors":[],"run_id":12}`)
	}))
	defer srv.Close()

	c := Client{BaseURL: srv.URL, Key: "k"}
	out, err := c.Send(context.Background(), "20261218-231048_qwen3-4b.json", body)
	if err != nil {
		t.Fatal(err)
	}
	if got.method != "POST" || got.path != "/submissions" || got.key != "k" || got.ctype != "application/json" ||
		got.name != "20261218-231048_qwen3-4b.json" || string(got.body) != string(body) {
		t.Errorf("request = %+v", got)
	}
	if out.ID != 7 || out.Status != "published" || out.RunID == nil || *out.RunID != 12 {
		t.Errorf("outcome = %+v", out)
	}
}

func TestSendReturnsHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusRequestEntityTooLarge)
		io.WriteString(w, `{"detail":"Result files are at most 5 MB."}`)
	}))
	defer srv.Close()
	_, err := Client{BaseURL: srv.URL, Key: "k"}.Send(context.Background(), "a.json", []byte("{}"))
	var he *HTTPError
	if !errors.As(err, &he) || he.Code != 413 || he.Detail != "Result files are at most 5 MB." {
		t.Errorf("err = %#v", err)
	}
}

func write(t *testing.T, dir, name string, b []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCheckFile(t *testing.T) {
	dir := t.TempDir()
	good := write(t, dir, "good.json", []byte(`{"a":1}`))
	if b, err := CheckFile(good); err != nil || string(b) != `{"a":1}` {
		t.Errorf("good file: %q %v", b, err)
	}
	big := write(t, dir, "big.json", []byte(`"`+strings.Repeat("x", MaxBytes)+`"`))
	for path, want := range map[string]string{
		dir:                        "is a folder",
		filepath.Join(dir, "nope"): "no such file",
		big:                        "over the platform's 5 MB limit",
		write(t, dir, "bad.json", []byte("not json")): "isn't a JSON result file",
	} {
		_, err := CheckFile(path)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("CheckFile(%s) = %v, want %q", filepath.Base(path), err, want)
		}
	}
}

func TestCheckURL(t *testing.T) {
	for _, ok := range []string{"https://api.isometron.dev", "http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000", "http://127.1.2.3"} {
		if err := CheckURL(ok); err != nil {
			t.Errorf("CheckURL(%q) = %v, want ok", ok, err)
		}
	}
	for _, bad := range []string{"http://192.168.1.5:8000", "http://api.isometron.dev", "http://localhost.evil.com"} {
		if err := CheckURL(bad); err == nil || !strings.Contains(err.Error(), "Use https:// so your sign-in isn't sent unencrypted") {
			t.Errorf("CheckURL(%q) = %v, want the https message", bad, err)
		}
	}
	for _, bad := range []string{"ftp://x", "not a url", "https://"} {
		if err := CheckURL(bad); err == nil || !strings.Contains(err.Error(), "isn't a web address") {
			t.Errorf("CheckURL(%q) = %v, want not a web address", bad, err)
		}
	}
}

func TestExpandPaths(t *testing.T) {
	dir := t.TempDir()
	b := write(t, dir, "b.json", []byte("{}"))
	a := write(t, dir, "a.json", []byte("{}"))
	write(t, dir, "host-20261209.txt", []byte("x"))
	write(t, dir, "sub/c.json", []byte("{}"))
	loose := write(t, t.TempDir(), "loose.json", []byte("{}"))
	empty := t.TempDir()
	got := ExpandPaths([]string{dir, empty, loose, "missing.json"})
	// A folder without result files stays in the list, so CheckFile can say so
	// on its own line while the other files are still sent (CLI #10).
	if want := []string{a, b, empty, loose, "missing.json"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	if _, err := CheckFile(empty); err == nil || err.Error() != "no result files in this folder" {
		t.Errorf("empty folder: %v", err)
	}
}

func TestCheckURLRefusesQueryFragmentUser(t *testing.T) {
	for _, bad := range []string{"https://host.example/?x=1", "https://host.example/#top", "https://user:pw@host.example", "http://me@localhost:8000"} {
		if err := CheckURL(bad); err == nil || !strings.Contains(err.Error(), "Use just the platform's address") {
			t.Errorf("CheckURL(%q) = %v, want the plain-address message", bad, err)
		}
	}
	if err := CheckURL("https://host.example/api"); err != nil {
		t.Errorf("a path is fine: %v", err)
	}
}

// A redirect must not carry the key anywhere, not even to the same platform:
// Go forwards custom headers such as X-Admin-Key when it follows one.
func TestSendDoesNotFollowRedirects(t *testing.T) {
	var leaked atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Admin-Key") != "" {
			leaked.Add(1)
		}
		w.WriteHeader(http.StatusCreated)
	}))
	defer other.Close()
	for _, code := range []int{http.StatusFound, http.StatusTemporaryRedirect} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, other.URL+"/submissions", code)
		}))
		_, err := Client{BaseURL: srv.URL, Key: "SECRET"}.Send(context.Background(), "a.json", []byte("{}"))
		srv.Close()
		var he *HTTPError
		if !errors.As(err, &he) || he.Code != code || !strings.Contains(he.Detail, "redirected to "+other.URL+"/submissions") {
			t.Errorf("%d: err = %v, want an HTTPError naming the redirect", code, err)
		}
	}
	if n := leaked.Load(); n != 0 {
		t.Errorf("the key reached the redirect target %d times", n)
	}
}

// ---------- v0.3: the platform calls behind login, logout and whoami ----------

// platform is a fake platform recording each request's method, path, headers and body.
type platform struct {
	t      *testing.T
	reqs   []*http.Request
	bodies []string
	answer func(w http.ResponseWriter, r *http.Request)
}

func (p *platform) start() string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		p.reqs = append(p.reqs, r)
		p.bodies = append(p.bodies, string(b))
		p.answer(w, r)
	}))
	p.t.Cleanup(srv.Close)
	return srv.URL
}

func answerJSON(code int, body string) func(http.ResponseWriter, *http.Request) {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		io.WriteString(w, body)
	}
}

func TestBearerWinsOverKey(t *testing.T) {
	p := &platform{t: t, answer: answerJSON(201, `{"id":1,"status":"published","reasons":[],"errors":[],"run_id":3}`)}
	c := Client{BaseURL: p.start(), Token: "iso_t", Key: "k"}
	if _, err := c.Send(context.Background(), "a.json", []byte("{}")); err != nil {
		t.Fatal(err)
	}
	r := p.reqs[0]
	if r.Header.Get("Authorization") != "Bearer iso_t" || r.Header.Get("X-Admin-Key") != "" {
		t.Errorf("headers: Authorization=%q X-Admin-Key=%q", r.Header.Get("Authorization"), r.Header.Get("X-Admin-Key"))
	}
}

func TestErrCodeParsed(t *testing.T) {
	p := &platform{t: t, answer: answerJSON(401, `{"detail":"That token expired after 90 days without use.","code":"token_expired"}`)}
	_, err := Client{BaseURL: p.start(), Token: "iso_t"}.Me(context.Background())
	var he *HTTPError
	if !errors.As(err, &he) || he.Code != 401 || he.ErrCode != "token_expired" {
		t.Errorf("err = %#v", err)
	}
}

func TestCLIConfig(t *testing.T) {
	p := &platform{t: t, answer: answerJSON(200, `{"github_client_id":"Ov23abc"}`)}
	id, err := Client{BaseURL: p.start()}.CLIConfig(context.Background())
	if err != nil || id != "Ov23abc" || p.reqs[0].URL.Path != "/auth/cli/config" || p.reqs[0].Method != "GET" {
		t.Errorf("CLIConfig = %q %v (%s %s)", id, err, p.reqs[0].Method, p.reqs[0].URL.Path)
	}
}

func TestExchangeGitHubSendsNameAndNeverFollowsRedirects(t *testing.T) {
	p := &platform{t: t, answer: answerJSON(200, `{"token":"iso_new","login":"alice"}`)}
	c := Client{BaseURL: p.start()}
	tok, login, err := c.ExchangeGitHub(context.Background(), "gho_x", "isometron CLI on linux/arm64")
	if err != nil || tok != "iso_new" || login != "alice" {
		t.Fatalf("ExchangeGitHub = %q %q %v", tok, login, err)
	}
	var sent map[string]string
	json.Unmarshal([]byte(p.bodies[0]), &sent)
	if p.reqs[0].URL.Path != "/auth/cli" || sent["github_token"] != "gho_x" || sent["name"] != "isometron CLI on linux/arm64" {
		t.Errorf("request %s %v", p.reqs[0].URL.Path, sent)
	}

	var leaked int
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { leaked++ }))
	defer other.Close()
	r := &platform{t: t, answer: func(w http.ResponseWriter, req *http.Request) {
		http.Redirect(w, req, other.URL+"/auth/cli", http.StatusTemporaryRedirect)
	}}
	if _, _, err := (Client{BaseURL: r.start()}).ExchangeGitHub(context.Background(), "gho_x", "n"); err == nil {
		t.Error("a redirect was followed")
	}
	if leaked != 0 {
		t.Error("the GitHub token reached the redirect target")
	}
}

func TestMe(t *testing.T) {
	p := &platform{t: t, answer: answerJSON(200, `{"login":"alice","name":"Alice","avatar_url":null,"tier":"free","is_admin":false,"created_at":"2026-12-22T01:00:00Z"}`)}
	me, err := Client{BaseURL: p.start(), Token: "iso_t"}.Me(context.Background())
	if err != nil || me.Login != "alice" || me.Tier != "free" || me.IsAdmin {
		t.Errorf("Me = %+v %v", me, err)
	}
	if p.reqs[0].Header.Get("Authorization") != "Bearer iso_t" {
		t.Error("Me didn't send the token")
	}
}

func TestRevokeToken(t *testing.T) {
	p := &platform{t: t, answer: func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(204) }}
	if err := (Client{BaseURL: p.start(), Token: "iso_t"}).RevokeToken(context.Background()); err != nil {
		t.Fatal(err)
	}
	if p.reqs[0].Method != "DELETE" || p.reqs[0].URL.Path != "/me/token" || p.reqs[0].Header.Get("Authorization") != "Bearer iso_t" {
		t.Errorf("request %s %s", p.reqs[0].Method, p.reqs[0].URL.Path)
	}
	gone := &platform{t: t, answer: answerJSON(404, `{"detail":"Not Found"}`)}
	var he *HTTPError
	if err := (Client{BaseURL: gone.start(), Token: "iso_t"}).RevokeToken(context.Background()); !errors.As(err, &he) || he.Code != 404 {
		t.Errorf("404: %v", err)
	}
}
