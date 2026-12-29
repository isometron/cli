package cli

import (
	"bytes"
	_ "embed"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/isometron/cli/internal/auth"
)

// fakePlatform answers POST /submissions with answers[filename] (status code
// and body) and counts requests. It insists on the key "k".
func fakePlatform(t *testing.T, answers map[string]string) (*httptest.Server, *atomic.Int32, *[]string) {
	t.Helper()
	var calls atomic.Int32
	var names []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		io.Copy(io.Discard, r.Body)
		if r.URL.Path != "/submissions" || r.Header.Get("X-Admin-Key") != "k" {
			w.WriteHeader(http.StatusUnauthorized)
			io.WriteString(w, `{"detail":"Wrong admin key."}`)
			return
		}
		name := r.URL.Query().Get("filename")
		names = append(names, name)
		w.WriteHeader(http.StatusCreated)
		io.WriteString(w, answers[name])
	}))
	t.Cleanup(srv.Close)
	t.Setenv("ISOMETRON_ADMIN_KEY", "k")
	t.Setenv("ISOMETRON_API_URL", srv.URL)
	return srv, &calls, &names
}

func resultFile(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(`{"schema_version":"0.1"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSubmitPrintsEachOutcome(t *testing.T) {
	fakePlatform(t, map[string]string{
		"a.json": `{"id":1,"status":"published","reasons":[],"errors":[],"run_id":12}`,
		"b.json": `{"id":2,"status":"needs_review","reasons":["new_hardware","flagged:cpu_fallback"],"errors":[],"run_id":null}`,
		"c.json": `{"id":3,"status":"duplicate","reasons":[],"errors":[],"run_id":null}`,
	})
	dir := t.TempDir()
	var out, errb bytes.Buffer
	code := Main([]string{"submit", resultFile(t, dir, "a.json"), resultFile(t, dir, "b.json"), resultFile(t, dir, "c.json")}, &out, &errb)
	if code != 0 {
		t.Errorf("exit code = %d, want 0 (stderr %q)", code, errb.String())
	}
	want := "a.json: published (run 12)\n" +
		"b.json: waiting for review: new hardware, flagged cpu_fallback\n" +
		"c.json: already on the platform\n" +
		"\nSent 3 files: 1 published, 1 waiting for review, 1 already on the platform.\n"
	if out.String() != want {
		t.Errorf("stdout:\n%s\nwant:\n%s", out.String(), want)
	}
}

func TestSubmitRejectedExitsOne(t *testing.T) {
	fakePlatform(t, map[string]string{
		"a.json": `{"id":1,"status":"rejected","reasons":[],"errors":["$.model.sha256: not in the spec v0.1 standard model set"],"run_id":null}`,
	})
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb); code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(out.String(), "a.json: rejected\n    $.model.sha256: not in the spec v0.1 standard model set\n") {
		t.Errorf("stdout = %q", out.String())
	}
}

func TestSubmitRefusesBadFilesLocally(t *testing.T) {
	_, calls, _ := fakePlatform(t, map[string]string{"good.json": `{"id":1,"status":"published","reasons":[],"errors":[],"run_id":5}`})
	dir := t.TempDir()
	big := filepath.Join(dir, "big.json")
	if err := os.WriteFile(big, bytes.Repeat([]byte(" "), 6<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	code := Main([]string{"submit", filepath.Join(dir, "missing.json"), big, resultFile(t, dir, "good.json")}, &out, &errb)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if n := calls.Load(); n != 1 {
		t.Errorf("requests = %d, want 1 (only the good file)", n)
	}
	for _, want := range []string{"missing.json: not sent: no such file", "big.json: not sent:", "good.json: published (run 5)", "2 files weren't sent."} {
		if !strings.Contains(out.String()+errb.String(), want) {
			t.Errorf("output lacks %q:\n%s%s", want, out.String(), errb.String())
		}
	}
}

func TestSubmitExplainsAuthFailures(t *testing.T) {
	srv, calls, _ := fakePlatform(t, nil)
	dir := t.TempDir()
	files := []string{"submit", resultFile(t, dir, "a.json"), resultFile(t, dir, "b.json")}

	t.Setenv("ISOMETRON_ADMIN_KEY", "wrong")
	var out, errb bytes.Buffer
	if code := Main(files, &out, &errb); code != 1 {
		t.Errorf("401: exit code = %d, want 1", code)
	}
	if all := out.String() + errb.String(); !strings.Contains(all, "The platform refused the key in ISOMETRON_ADMIN_KEY.") || strings.Contains(all, "rejected") {
		t.Errorf("401 output = %q", all)
	}
	if n := calls.Load(); n != 1 {
		t.Errorf("401: requests = %d, want 1 (stop after the first)", n)
	}

	off := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		io.WriteString(w, `{"detail":"Not Found"}`)
	}))
	defer off.Close()
	_ = srv
	out.Reset()
	errb.Reset()
	if code := Main(append(files, "--url", off.URL), &out, &errb); code != 1 {
		t.Errorf("404: exit code = %d, want 1", code)
	}
	if all := out.String() + errb.String(); !strings.Contains(all, "Submissions are switched off on "+off.URL) {
		t.Errorf("404 output = %q", all)
	}
}

func TestSubmitNotSignedIn(t *testing.T) {
	t.Setenv("ISOMETRON_ADMIN_KEY", "")
	t.Setenv("ISOMETRON_API_URL", "http://localhost:8000")
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb); code != 2 {
		t.Errorf("exit code = %d, want 2", code)
	}
	if !strings.Contains(errb.String(), "Not signed in to http://localhost:8000. Run `isometron login`.") {
		t.Errorf("stderr = %q", errb.String())
	}
}

func TestSubmitUnreachable(t *testing.T) {
	t.Setenv("ISOMETRON_ADMIN_KEY", "k")
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", "--url", "http://127.0.0.1:1", resultFile(t, t.TempDir(), "a.json")}, &out, &errb); code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(out.String()+errb.String(), "Can't reach the platform at http://127.0.0.1:1") {
		t.Errorf("output = %q", out.String()+errb.String())
	}
}

func TestSubmitRefusesPlainHTTPToOtherHosts(t *testing.T) {
	t.Setenv("ISOMETRON_ADMIN_KEY", "k")
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", "--url", "http://192.168.1.5:8000", resultFile(t, t.TempDir(), "a.json")}, &out, &errb); code != 2 {
		t.Errorf("exit code = %d, want 2", code)
	}
	if !strings.Contains(errb.String(), "Use https://") {
		t.Errorf("stderr = %q", errb.String())
	}
}

func TestSubmitsAFolder(t *testing.T) {
	_, _, names := fakePlatform(t, map[string]string{
		"20261209-231523_qwen3-4b.json":   `{"id":1,"status":"duplicate","reasons":[],"errors":[],"run_id":null}`,
		"20261209-231650_qwen3.5-9b.json": `{"id":2,"status":"duplicate","reasons":[],"errors":[],"run_id":null}`,
	})
	dir := t.TempDir()
	resultFile(t, dir, "20261209-231650_qwen3.5-9b.json")
	resultFile(t, dir, "20261209-231523_qwen3-4b.json")
	if err := os.WriteFile(filepath.Join(dir, "host-20261209-231000.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", dir}, &out, &errb); code != 0 {
		t.Errorf("exit code = %d, want 0 (%s%s)", code, out.String(), errb.String())
	}
	if got := strings.Join(*names, " "); got != "20261209-231523_qwen3-4b.json 20261209-231650_qwen3.5-9b.json" {
		t.Errorf("sent %q", got)
	}
}

func TestDefaultPlatformIsLocalhost(t *testing.T) {
	t.Setenv("ISOMETRON_API_URL", "")
	if got := platformURL(""); got != "http://localhost:8000" {
		t.Errorf("default = %q", got)
	}
	t.Setenv("ISOMETRON_API_URL", "https://api.example/")
	if got := platformURL(""); got != "https://api.example" {
		t.Errorf("env = %q", got)
	}
	if got := platformURL("http://127.0.0.1:9/"); got != "http://127.0.0.1:9" {
		t.Errorf("flag = %q", got)
	}
}

// ---------- v0.3: submitting as yourself ----------

// headerPlatform records each submission's auth headers and answers 201 published,
// or the given refusal.
func headerPlatform(t *testing.T, refuse string) (*[]http.Header, string) {
	t.Helper()
	var seen []http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		seen = append(seen, r.Header.Clone())
		if refuse != "" {
			w.WriteHeader(401)
			fmt.Fprintf(w, `{"detail":"x","code":%q}`, refuse)
			return
		}
		w.WriteHeader(201)
		io.WriteString(w, `{"id":1,"status":"published","reasons":[],"errors":[],"run_id":7}`)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("ISOMETRON_API_URL", srv.URL)
	t.Setenv("ISOMETRON_ADMIN_KEY", "")
	t.Setenv("ISOMETRON_TOKEN", "")
	return &seen, srv.URL
}

func TestSubmitUsesSavedLogin(t *testing.T) {
	seen, addr := headerPlatform(t, "")
	t.Setenv("ISOMETRON_ADMIN_KEY", "k")
	if err := auth.Save(addr, auth.Credential{Token: "iso_saved", Login: "alice"}); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb); code != 0 {
		t.Fatalf("exit %d: %s%s", code, out.String(), errb.String())
	}
	h := (*seen)[0]
	if h.Get("Authorization") != "Bearer iso_saved" || h.Get("X-Admin-Key") != "" {
		t.Errorf("headers: %v", h)
	}
}

func TestSubmitEnvTokenWins(t *testing.T) {
	seen, addr := headerPlatform(t, "")
	auth.Save(addr, auth.Credential{Token: "iso_saved", Login: "alice"})
	t.Setenv("ISOMETRON_TOKEN", "iso_env")
	var out, errb bytes.Buffer
	Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	if got := (*seen)[0].Get("Authorization"); got != "Bearer iso_env" {
		t.Errorf("Authorization = %q", got)
	}
}

func TestSubmitFallsBackToAdminKey(t *testing.T) {
	seen, _ := headerPlatform(t, "")
	t.Setenv("ISOMETRON_ADMIN_KEY", "k")
	var out, errb bytes.Buffer
	Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	h := (*seen)[0]
	if h.Get("X-Admin-Key") != "k" || h.Get("Authorization") != "" {
		t.Errorf("headers: %v", h)
	}
}

func TestSubmitExpiredTokenMessage(t *testing.T) {
	_, addr := headerPlatform(t, "token_expired")
	auth.Save(addr, auth.Credential{Token: "iso_old", Login: "alice"})
	var out, errb bytes.Buffer
	code := Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	all := out.String() + errb.String()
	if code != 1 || !strings.Contains(all, "Your sign-in expired after 90 days unused. Run `isometron login`.") {
		t.Errorf("exit %d:\n%s", code, all)
	}
}

func TestSubmitEnvTokenRefusedSaysReplaceIt(t *testing.T) {
	headerPlatform(t, "token_revoked")
	t.Setenv("ISOMETRON_TOKEN", "iso_bad")
	var out, errb bytes.Buffer
	Main([]string{"submit", resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	if all := out.String() + errb.String(); !strings.Contains(all, "Your sign-in was revoked. Replace ISOMETRON_TOKEN") {
		t.Errorf("output:\n%s", all)
	}
}

func TestFolderWithoutResultsIsOneLine(t *testing.T) {
	_, _, names := fakePlatform(t, map[string]string{
		"a.json": `{"id":1,"status":"duplicate","reasons":[],"errors":[],"run_id":null}`,
	})
	empty := filepath.Join(t.TempDir(), "empty-folder")
	if err := os.Mkdir(empty, 0o755); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	code := Main([]string{"submit", empty, resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	if code != 1 {
		t.Errorf("exit code = %d, want 1 (%s%s)", code, out.String(), errb.String())
	}
	if !strings.Contains(out.String(), "empty-folder: not sent: no result files in this folder\n") {
		t.Errorf("stdout = %q", out.String())
	}
	if got := strings.Join(*names, " "); got != "a.json" {
		t.Errorf("sent %q, want the other file still sent", got)
	}
}

// A certificate problem says so (not "can't reach"), and never shows the token.
func TestTLSErrorIsShown(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	t.Cleanup(srv.Close)
	t.Setenv("ISOMETRON_TOKEN", "iso_secret_value")
	var out, errb bytes.Buffer
	code := Main([]string{"submit", "--url", srv.URL, resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	all := out.String() + errb.String()
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(all, "Couldn't connect securely to "+srv.URL) || !strings.Contains(all, "certificate") {
		t.Errorf("output = %q", all)
	}
	if strings.Contains(all, "iso_secret_value") {
		t.Error("the token was printed")
	}
}

//go:embed testdata/v0.1-result-qwen3-4b-m4.json
var v01Result []byte

// v0.1 result files are never re-written: submit still sends them, byte for
// byte, next to v0.2 files (a real v0.1 file from an M4 Mac, log shortened).
func TestV01FilesStillSubmit(t *testing.T) {
	var bodies [][]byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, b)
		w.WriteHeader(http.StatusCreated)
		io.WriteString(w, `{"id":1,"status":"published","reasons":[],"errors":[],"run_id":3}`)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("ISOMETRON_API_URL", srv.URL)
	t.Setenv("ISOMETRON_TOKEN", "iso_x")
	dir := t.TempDir()
	v01 := filepath.Join(dir, "20261207-025433_qwen3-4b.json")
	v02 := filepath.Join(dir, "20261228-140000_sustained.json")
	if err := os.WriteFile(v01, v01Result, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(v02, []byte(`{"schema_version":"0.2","kind":"sustained"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	if code := Main([]string{"submit", dir}, &out, &errb); code != 0 {
		t.Fatalf("exit %d: %s%s", code, out.String(), errb.String())
	}
	if len(bodies) != 2 || !bytes.Equal(bodies[0], v01Result) {
		t.Errorf("sent %d files; the v0.1 file was changed on the way", len(bodies))
	}
	if !strings.Contains(out.String(), "20261207-025433_qwen3-4b.json: published (run 3)") {
		t.Errorf("output:\n%s", out.String())
	}
}
