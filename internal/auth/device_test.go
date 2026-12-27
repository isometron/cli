package auth

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeGitHub answers the device-flow endpoints. Each poll takes the next
// answer from polls; the last one repeats.
type fakeGitHub struct {
	mu        sync.Mutex
	polls     []map[string]any
	n         int
	startForm url.Values
	pollForms []url.Values
}

func (f *fakeGitHub) server(t *testing.T) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Accept") != "application/json" {
			t.Errorf("%s: Accept = %q", r.URL.Path, r.Header.Get("Accept"))
		}
		r.ParseForm()
		f.mu.Lock()
		defer f.mu.Unlock()
		switch r.URL.Path {
		case "/login/device/code":
			f.startForm = r.PostForm
			json.NewEncoder(w).Encode(map[string]any{
				"device_code": "dev123", "user_code": "WDJB-MJHT",
				"verification_uri": "https://github.com/login/device", "interval": 5, "expires_in": 900,
			})
		case "/login/oauth/access_token":
			f.pollForms = append(f.pollForms, r.PostForm)
			a := f.polls[min(f.n, len(f.polls)-1)]
			f.n++
			switch {
			case a["_status"] != nil: // an HTTP error from GitHub
				for k, v := range a {
					if strings.HasPrefix(k, "_header:") {
						w.Header().Set(strings.TrimPrefix(k, "_header:"), v.(string))
					}
				}
				w.WriteHeader(a["_status"].(int))
				if b, ok := a["_body"].(string); ok {
					w.Write([]byte(b))
				}
			case a["_drop"] != nil: // the connection drops mid-answer
				conn, _, _ := w.(http.Hijacker).Hijack()
				conn.Close()
			default:
				json.NewEncoder(w).Encode(a)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

// fakeClock is a wall clock that moves only when told to.
type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time { return c.t }

func device(t *testing.T, f *fakeGitHub) (Device, *[]time.Duration) {
	d, sleeps, _ := clockedDevice(t, f)
	return d, sleeps
}

// clockedDevice is device with its fake clock, which each sleep moves on.
func clockedDevice(t *testing.T, f *fakeGitHub) (Device, *[]time.Duration, *fakeClock) {
	var sleeps []time.Duration
	clock := &fakeClock{t: time.Date(2026, 12, 26, 12, 0, 0, 0, time.UTC)}
	d := Device{BaseURL: f.server(t).URL, Now: clock.now, Sleep: func(d time.Duration) {
		sleeps = append(sleeps, d)
		clock.t = clock.t.Add(d)
	}}
	return d, &sleeps, clock
}

var pending = map[string]any{"error": "authorization_pending"}

func TestStartSendsClientID(t *testing.T) {
	f := &fakeGitHub{}
	d, _ := device(t, f)
	dc, err := d.Start(context.Background(), "Ov23abc")
	if err != nil {
		t.Fatal(err)
	}
	if f.startForm.Get("client_id") != "Ov23abc" {
		t.Errorf("client_id = %q", f.startForm.Get("client_id"))
	}
	if dc.UserCode != "WDJB-MJHT" || dc.VerificationURI != "https://github.com/login/device" || dc.Interval != 5 || dc.DeviceCode != "dev123" {
		t.Errorf("DeviceCode = %+v", dc)
	}
}

func TestNoScopeRequested(t *testing.T) {
	f := &fakeGitHub{}
	d, _ := device(t, f)
	d.Start(context.Background(), "Ov23abc")
	if _, ok := f.startForm["scope"]; ok {
		t.Errorf("a scope was requested: %q", f.startForm.Get("scope"))
	}
}

func TestPollPendingThenToken(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{pending, pending, {"access_token": "gho_x", "token_type": "bearer"}}}
	d, sleeps := device(t, f)
	tok, err := d.Poll(context.Background(), "Ov23abc", DeviceCode{DeviceCode: "dev123", Interval: 5, ExpiresIn: 900})
	if err != nil || tok != "gho_x" {
		t.Fatalf("Poll = %q %v", tok, err)
	}
	if len(*sleeps) != 3 || (*sleeps)[0] != 5*time.Second || (*sleeps)[2] != 5*time.Second {
		t.Errorf("sleeps = %v, want three of 5s", *sleeps)
	}
	last := f.pollForms[len(f.pollForms)-1]
	if last.Get("grant_type") != "urn:ietf:params:oauth:grant-type:device_code" || last.Get("device_code") != "dev123" || last.Get("client_id") != "Ov23abc" {
		t.Errorf("poll form = %v", last)
	}
}

func TestPollSlowDown(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{{"error": "slow_down", "interval": 10}, pending, {"access_token": "gho_x"}}}
	d, sleeps := device(t, f)
	if _, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); err != nil {
		t.Fatal(err)
	}
	if want := []time.Duration{5 * time.Second, 10 * time.Second, 10 * time.Second}; len(*sleeps) != 3 || (*sleeps)[1] != want[1] || (*sleeps)[2] != want[2] {
		t.Errorf("sleeps = %v, want %v", *sleeps, want)
	}
}

func TestPollDeniedAndExpired(t *testing.T) {
	for answer, want := range map[string]error{"access_denied": ErrDenied, "expired_token": ErrExpired} {
		f := &fakeGitHub{polls: []map[string]any{pending, {"error": answer}}}
		d, _ := device(t, f)
		if _, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); !errors.Is(err, want) {
			t.Errorf("%s: err = %v, want %v", answer, err, want)
		}
	}
	f := &fakeGitHub{polls: []map[string]any{{"error": "unsupported_grant_type", "error_description": "The grant type is not supported."}}}
	d, _ := device(t, f)
	if _, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); err == nil || !strings.Contains(err.Error(), "not supported") {
		t.Errorf("other error: %v", err)
	}
}

func TestPollGivesUpAtExpiry(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{pending}}
	d, sleeps := device(t, f)
	_, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 12})
	if !errors.Is(err, ErrExpired) || len(*sleeps) > 3 {
		t.Errorf("err = %v after %d sleeps", err, len(*sleeps))
	}
}

func TestPollStopsOnCancel(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{pending}}
	ctx, cancel := context.WithCancel(context.Background())
	d := Device{BaseURL: f.server(t).URL, Sleep: func(time.Duration) { cancel() }}
	if _, err := d.Poll(ctx, "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
}

// One blip, a GitHub 5xx or a rate limit doesn't end the wait (CLI #18).
func TestPollRetriesTransientErrors(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{
		pending, {"_status": 502}, {"_drop": true}, {"_status": 429}, pending, {"access_token": "gho_ok"},
	}}
	d, sleeps := device(t, f)
	tok, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900})
	if err != nil || tok != "gho_ok" {
		t.Fatalf("Poll = %q, %v", tok, err)
	}
	// Three errors in a row: the wait after the third grows by 5 s.
	want := []time.Duration{5, 5, 5, 5, 10, 10}
	for i := range want {
		want[i] *= time.Second
	}
	if !slices.Equal(*sleeps, want) {
		t.Errorf("sleeps = %v, want %v", *sleeps, want)
	}
}

func TestPollGivesUpAtExpiryThroughErrors(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{{"_status": 503}}}
	d, _ := device(t, f)
	_, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 30})
	if !errors.Is(err, ErrExpired) {
		t.Errorf("err = %v, want ErrExpired", err)
	}
}

// slowNetwork fails every request after it "took" the given time on the
// fake clock, as a fully-down network does after the client's timeout.
type slowNetwork struct {
	clock *fakeClock
	took  time.Duration
	n     int
}

func (s *slowNetwork) RoundTrip(*http.Request) (*http.Response, error) {
	s.n++
	s.clock.t = s.clock.t.Add(s.took)
	return nil, errors.New("dial tcp: i/o timeout")
}

// With the network down each poll also spends the client's timeout; the wait
// still ends when the code expires by the wall clock, not after ~31 min.
func TestPollExpiresByWallClock(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{pending}}
	d, _, clock := clockedDevice(t, f)
	net := &slowNetwork{clock: clock, took: 30 * time.Second}
	d.HTTP = &http.Client{Transport: net}
	start := clock.t
	_, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900})
	if !errors.Is(err, ErrExpired) {
		t.Fatalf("err = %v, want ErrExpired", err)
	}
	if took := clock.t.Sub(start); took > 900*time.Second+30*time.Second {
		t.Errorf("gave up after %v (%d polls), want 15 min plus at most one request", took, net.n)
	}
}

// When GitHub stops answering, the caller is told once (it may say so), and
// the wait goes on.
func TestPollReportsUnansweredOnce(t *testing.T) {
	f := &fakeGitHub{polls: []map[string]any{
		{"_status": 502}, {"_status": 502}, {"_status": 502}, {"_status": 503}, {"_status": 503}, {"_status": 503}, pending, {"access_token": "gho_ok"},
	}}
	d, _ := device(t, f)
	told := 0
	d.Unanswered = func() { told++ }
	if tok, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); err != nil || tok != "gho_ok" {
		t.Fatalf("Poll = %q, %v", tok, err)
	}
	if told != 1 {
		t.Errorf("Unanswered called %d times, want 1", told)
	}
	// One blip doesn't count as GitHub not answering.
	f = &fakeGitHub{polls: []map[string]any{{"_status": 502}, pending, {"access_token": "gho_ok"}}}
	d, _ = device(t, f)
	told = 0
	d.Unanswered = func() { told++ }
	d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900})
	if told != 0 {
		t.Errorf("after one blip: Unanswered called %d times", told)
	}
}

// GitHub's rate limit can come as a 403: waited out like a 429. Any other 403
// still ends the sign-in.
func TestPollRateLimit403IsTransient(t *testing.T) {
	for name, limited := range map[string]map[string]any{
		"header": {"_status": 403, "_header:X-Ratelimit-Remaining": "0", "_body": `{"message":"API rate limit exceeded"}`},
		"body":   {"_status": 403, "_body": `{"message":"You have exceeded a secondary rate limit. Please wait a few minutes before you try again."}`},
	} {
		f := &fakeGitHub{polls: []map[string]any{limited, {"access_token": "gho_ok"}}}
		d, _ := device(t, f)
		if tok, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); err != nil || tok != "gho_ok" {
			t.Errorf("%s: Poll = %q, %v", name, tok, err)
		}
	}
	f := &fakeGitHub{polls: []map[string]any{{"_status": 403, "_body": `{"message":"Forbidden"}`}, {"access_token": "gho_ok"}}}
	d, _ := device(t, f)
	if _, err := d.Poll(context.Background(), "c", DeviceCode{DeviceCode: "d", Interval: 5, ExpiresIn: 900}); err == nil {
		t.Error("a plain 403 was waited out")
	}
}
