package submit

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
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
		if err := CheckURL(bad); err == nil || !strings.Contains(err.Error(), "Use https:// so the key isn't sent unencrypted") {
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
	got, err := ExpandPaths([]string{dir, loose, "missing.json"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{a, b, loose, "missing.json"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	empty := t.TempDir()
	if _, err := ExpandPaths([]string{empty}); err == nil || err.Error() != "no .json files in "+empty {
		t.Errorf("empty folder: %v", err)
	}
}
