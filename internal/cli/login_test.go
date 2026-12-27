package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/isometron/cli/internal/auth"
)

// fakeGitHubDevice answers the device flow: a code, then the given poll answer.
func fakeGitHubDevice(t *testing.T, poll map[string]any) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/login/device/code":
			json.NewEncoder(w).Encode(map[string]any{"device_code": "dev", "user_code": "WDJB-MJHT", "verification_uri": "https://github.com/login/device", "interval": 5, "expires_in": 900})
		case "/login/oauth/access_token":
			json.NewEncoder(w).Encode(poll)
		}
	}))
	t.Cleanup(srv.Close)
	old := newDevice
	newDevice = func() auth.Device { return auth.Device{BaseURL: srv.URL, Sleep: func(time.Duration) {}} }
	t.Cleanup(func() { newDevice = old })
}

// fakeAuthPlatform answers the platform's sign-in endpoints and records requests.
type fakeAuthPlatform struct {
	calls      atomic.Int32
	name       string
	revoke     int // status for DELETE /me/token
	revokeBody string
	meCode     int
	meBody     string
	configOff  bool
	onExchange func() // runs while POST /auth/cli is being answered
}

func (p *fakeAuthPlatform) start(t *testing.T) string {
	if p.revoke == 0 {
		p.revoke = 204
	}
	if p.meCode == 0 {
		p.meCode, p.meBody = 200, `{"login":"alice","name":"Alice","tier":"free","is_admin":false}`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p.calls.Add(1)
		b, _ := io.ReadAll(r.Body)
		switch r.Method + " " + r.URL.Path {
		case "GET /auth/cli/config":
			if p.configOff {
				http.NotFound(w, r)
				return
			}
			io.WriteString(w, `{"github_client_id":"Ov23abc"}`)
		case "POST /auth/cli":
			var in map[string]string
			json.Unmarshal(b, &in)
			p.name = in["name"]
			if p.onExchange != nil {
				p.onExchange()
			}
			io.WriteString(w, `{"token":"iso_SECRETTOKEN","login":"alice"}`)
		case "GET /me":
			w.WriteHeader(p.meCode)
			io.WriteString(w, p.meBody)
		case "DELETE /me/token":
			w.WriteHeader(p.revoke)
			io.WriteString(w, p.revokeBody)
		}
	}))
	t.Cleanup(srv.Close)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("ISOMETRON_API_URL", srv.URL)
	t.Setenv("ISOMETRON_TOKEN", "")
	return srv.URL
}

func runCmd(args ...string) (int, string) {
	var out bytes.Buffer
	code := Main(args, &out, &out)
	return code, out.String()
}

func TestLoginSavesToken(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_GITHUBTOKEN"})
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	code, out := runCmd("login")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	for _, want := range []string{"https://github.com/login/device", "WDJB-MJHT", "Signed in to " + addr + " as alice."} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	for _, secret := range []string{"iso_SECRETTOKEN", "gho_GITHUBTOKEN"} {
		if strings.Contains(out, secret) {
			t.Errorf("a token was printed: %s", secret)
		}
	}
	c, ok, err := auth.Load(addr)
	if err != nil || !ok || c.Token != "iso_SECRETTOKEN" || c.Login != "alice" {
		t.Errorf("saved %+v %v %v", c, ok, err)
	}
	b, _ := os.ReadFile(auth.Path())
	if strings.Contains(string(b), "gho_GITHUBTOKEN") {
		t.Error("the GitHub token was written to disk")
	}
}

func TestLoginDefaultTokenName(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_x"})
	p := &fakeAuthPlatform{}
	p.start(t)
	runCmd("login")
	if p.name != "isometron CLI on "+runtime.GOOS+"/"+runtime.GOARCH {
		t.Errorf("name = %q", p.name)
	}
	if host, _ := os.Hostname(); host != "" && strings.Contains(p.name, host) {
		t.Error("the token name contains the hostname")
	}
	runCmd("login", "--name", "Pi in the closet")
	if p.name != "Pi in the closet" {
		t.Errorf("--name = %q", p.name)
	}
}

func TestLoginWhenSignInIsOff(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_x"})
	p := &fakeAuthPlatform{configOff: true}
	p.start(t)
	code, out := runCmd("login")
	if code != 1 || !strings.Contains(out, "doesn't support signing in from the CLI") {
		t.Errorf("exit %d:\n%s", code, out)
	}
}

func TestLoginDenied(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"error": "access_denied"})
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	code, out := runCmd("login")
	if code != 1 || !strings.Contains(out, "declined") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load(addr); ok {
		t.Error("something was saved")
	}
}

func TestLoginCancelledSavesNothing(t *testing.T) {
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/login/device/code" {
			json.NewEncoder(w).Encode(map[string]any{"device_code": "dev", "user_code": "C", "verification_uri": "u", "interval": 5, "expires_in": 900})
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"error": "authorization_pending"})
	}))
	defer srv.Close()
	old := newDevice
	defer func() { newDevice = old }()
	newDevice = func() auth.Device {
		return auth.Device{BaseURL: srv.URL, Sleep: func(time.Duration) { cancelLogin() }}
	}
	code, out := runCmd("login")
	if code != 1 || !strings.Contains(out, "Stopped. Not signed in.") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load(addr); ok {
		t.Error("something was saved")
	}
}

func TestAuthCommandsRefusePlainHTTP(t *testing.T) {
	p := &fakeAuthPlatform{}
	p.start(t)
	for _, cmd := range []string{"login", "logout", "whoami"} {
		code, out := runCmd(cmd, "--url", "http://192.168.1.5:8000")
		if code != 2 || !strings.Contains(out, "Use https://") {
			t.Errorf("%s: exit %d:\n%s", cmd, code, out)
		}
	}
	if p.calls.Load() != 0 {
		t.Errorf("%d requests were made", p.calls.Load())
	}
}

func saveLogin(t *testing.T, addr string) {
	t.Helper()
	if err := auth.Save(addr, auth.Credential{Token: "iso_saved", Login: "alice"}); err != nil {
		t.Fatal(err)
	}
}

func TestLogoutRevokesAndForgets(t *testing.T) {
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	saveLogin(t, addr)
	code, out := runCmd("logout")
	if code != 0 || !strings.Contains(out, "Signed out of "+addr) {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load(addr); ok {
		t.Error("still saved")
	}
	code, out = runCmd("logout")
	if code != 0 || !strings.Contains(out, "Not signed in to "+addr) {
		t.Errorf("second logout: exit %d:\n%s", code, out)
	}
}

func TestLogoutForgetsARefusedToken(t *testing.T) {
	p := &fakeAuthPlatform{revoke: 401, revokeBody: `{"detail":"x","code":"token_revoked"}`}
	addr := p.start(t)
	saveLogin(t, addr)
	if code, out := runCmd("logout"); code != 0 {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load(addr); ok {
		t.Error("a token the platform already refuses was kept")
	}
}

func TestLogoutKeepsTokenWhenRevokeFails(t *testing.T) {
	for _, status := range []int{500, 404} {
		p := &fakeAuthPlatform{revoke: status}
		addr := p.start(t)
		saveLogin(t, addr)
		code, out := runCmd("logout")
		if code != 1 || !strings.Contains(out, "logout --forget") {
			t.Errorf("%d: exit %d:\n%s", status, code, out)
		}
		if _, ok, _ := auth.Load(addr); !ok {
			t.Errorf("%d: the token was forgotten although it may still work", status)
		}
	}
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	saveLogin(t, "http://127.0.0.1:1")
	code, out := runCmd("logout", "--url", "http://127.0.0.1:1")
	if code != 1 || !strings.Contains(out, "Can't reach") {
		t.Errorf("unreachable: exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load("http://127.0.0.1:1"); !ok {
		t.Error("unreachable: the token was forgotten")
	}
}

func TestLogoutForget(t *testing.T) {
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	saveLogin(t, addr)
	if code, out := runCmd("logout", "--forget"); code != 0 || !strings.Contains(out, "Forgot") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if p.calls.Load() != 0 {
		t.Error("--forget contacted the platform")
	}
	if _, ok, _ := auth.Load(addr); ok {
		t.Error("still saved")
	}
}

func TestWhoami(t *testing.T) {
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	if code, out := runCmd("whoami"); code != 2 || !strings.Contains(out, "Not signed in to "+addr+". Run `isometron login`.") {
		t.Errorf("signed out: exit %d:\n%s", code, out)
	}
	saveLogin(t, addr)
	if code, out := runCmd("whoami"); code != 0 || !strings.Contains(out, "Signed in to "+addr+" as alice (free tier).") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	p.meBody = `{"login":"me","tier":"free","is_admin":true}`
	if _, out := runCmd("whoami"); !strings.Contains(out, "as me (admin).") {
		t.Errorf("admin:\n%s", out)
	}
}

func TestWhoamiExpired(t *testing.T) {
	p := &fakeAuthPlatform{meCode: 401, meBody: `{"detail":"x","code":"token_expired"}`}
	addr := p.start(t)
	saveLogin(t, addr)
	code, out := runCmd("whoami")
	if code != 1 || !strings.Contains(out, "Your sign-in expired after 90 days unused. Run `isometron login`.") {
		t.Errorf("exit %d:\n%s", code, out)
	}
}

func TestLogoutKeepsTokenOnOtherRefusals(t *testing.T) {
	// A 401 the platform didn't mean as "this token is dead" (a proxy that strips
	// Authorization answers token_missing) must not forget a token that may work.
	p := &fakeAuthPlatform{revoke: 401}
	p.revokeBody = `{"detail":"x","code":"token_missing"}`
	addr := p.start(t)
	saveLogin(t, addr)
	if code, out := runCmd("logout"); code != 1 || !strings.Contains(out, "logout --forget") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if _, ok, _ := auth.Load(addr); !ok {
		t.Error("forgot a token that may still work")
	}
}

func TestLoginChecksCredentialsFileFirst(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_x"})
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	saveLogin(t, addr)
	if err := os.Chmod(auth.Path(), 0o644); err != nil {
		t.Fatal(err)
	}
	code, out := runCmd("login")
	if code != 1 || !strings.Contains(out, "chmod 600") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if p.calls.Load() != 0 {
		t.Errorf("%d platform requests before the file problem was reported", p.calls.Load())
	}
}

func TestStoppedLoginDoesNotSayUnreachable(t *testing.T) {
	// Ctrl-C while asking the platform for its settings is "Stopped", not "can't reach".
	p := &fakeAuthPlatform{}
	addr := p.start(t)
	_ = addr
	if got := reachError(context.Canceled, "http://x"); strings.Contains(got, "Can't reach") {
		t.Errorf("reachError(Canceled) = %q", got)
	}
	if got := reachError(errors.New("the platform's answer had no token"), "http://x"); !strings.Contains(got, "had no token") {
		t.Errorf("reachError(other) = %q", got)
	}
}

// Ctrl-C while the platform is issuing the token: the token is still saved, so
// none is left on the platform that this machine doesn't know about (CLI #18).
func TestCtrlCDuringExchangeStillSaves(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_x"})
	// Ctrl-C twice, then give the CLI a moment to answer before the platform does.
	p := &fakeAuthPlatform{onExchange: func() { cancelLogin(); cancelLogin(); time.Sleep(200 * time.Millisecond) }}
	addr := p.start(t)
	code, out := runCmd("login")
	if code != 0 || !strings.Contains(out, "Finishing sign-in") || !strings.Contains(out, "Signed in to") {
		t.Fatalf("exit %d: %s", code, out)
	}
	// Ctrl-C gets an answer, once, saying why it's not stopping.
	if n := strings.Count(out, "Still finishing sign-in (up to 30 s) so the token isn't left behind…"); n != 1 {
		t.Errorf("'Still finishing' said %d times:\n%s", n, out)
	}
	c, ok, err := auth.Load(addr)
	if err != nil || !ok || c.Token != "iso_SECRETTOKEN" {
		t.Errorf("saved = %+v, %v, %v", c, ok, err)
	}
}

const oldPlatformText = "doesn't support signing in from the CLI (it may be older than v0.3.1, or have sign-in switched off)"

func TestWhoamiOldPlatform(t *testing.T) {
	p := &fakeAuthPlatform{meCode: 404, meBody: `{"detail":"Not Found"}`}
	addr := p.start(t)
	saveLogin(t, addr)
	code, out := runCmd("whoami")
	if code != 1 || !strings.Contains(out, oldPlatformText) {
		t.Errorf("exit %d: %s", code, out)
	}
}

func TestLogoutOldPlatform(t *testing.T) {
	p := &fakeAuthPlatform{revoke: 404, revokeBody: `{"detail":"Not Found"}`}
	addr := p.start(t)
	saveLogin(t, addr)
	code, out := runCmd("logout")
	if code != 1 || !strings.Contains(out, oldPlatformText) || !strings.Contains(out, "logout --forget") {
		t.Errorf("exit %d: %s", code, out)
	}
	if _, ok, _ := auth.Load(addr); !ok {
		t.Error("the sign-in was forgotten although the platform couldn't revoke it")
	}
}

// Without Ctrl-C there's no "Still finishing" line.
func TestExchangeWithoutCtrlCSaysNothingMore(t *testing.T) {
	fakeGitHubDevice(t, map[string]any{"access_token": "gho_x"})
	p := &fakeAuthPlatform{}
	p.start(t)
	if code, out := runCmd("login"); code != 0 || strings.Contains(out, "Still finishing") {
		t.Errorf("exit %d: %s", code, out)
	}
}

// When GitHub stops answering, login says so once and keeps waiting.
func TestLoginSaysWhenGitHubIsNotAnswering(t *testing.T) {
	var polls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/login/device/code":
			json.NewEncoder(w).Encode(map[string]any{"device_code": "dev", "user_code": "C", "verification_uri": "u", "interval": 5, "expires_in": 900})
		case "/login/oauth/access_token":
			if polls.Add(1) <= 6 {
				w.WriteHeader(http.StatusBadGateway)
				return
			}
			json.NewEncoder(w).Encode(map[string]any{"access_token": "gho_x"})
		}
	}))
	t.Cleanup(srv.Close)
	old := newDevice
	newDevice = func() auth.Device { return auth.Device{BaseURL: srv.URL, Sleep: func(time.Duration) {}} }
	t.Cleanup(func() { newDevice = old })
	p := &fakeAuthPlatform{}
	p.start(t)
	code, out := runCmd("login")
	if code != 0 || !strings.Contains(out, "Signed in to") {
		t.Fatalf("exit %d: %s", code, out)
	}
	if n := strings.Count(out, "GitHub isn't answering; still waiting…"); n != 1 {
		t.Errorf("said %d times:\n%s", n, out)
	}
}
