package auth

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// ErrDenied: the person declined the sign-in on GitHub.
var ErrDenied = errors.New("sign-in was declined on GitHub")

// ErrExpired: the code expired before anyone approved it.
var ErrExpired = errors.New("the sign-in code expired before it was approved")

// transient is trouble worth waiting out: the network, GitHub's own errors, or
// its rate limit.
type transient struct{ err error }

func (t transient) Error() string { return t.err.Error() }
func (t transient) Unwrap() error { return t.err }

// DeviceCode is GitHub's answer to starting a device-flow sign-in.
type DeviceCode struct {
	DeviceCode      string `json:"device_code"`
	UserCode        string `json:"user_code"`
	VerificationURI string `json:"verification_uri"`
	Interval        int    `json:"interval"`
	ExpiresIn       int    `json:"expires_in"`
}

// Device runs GitHub's OAuth device flow. BaseURL defaults to
// https://github.com; HTTP, Sleep and Now can be replaced in tests.
type Device struct {
	BaseURL string
	HTTP    *http.Client
	Sleep   func(time.Duration)
	Now     func() time.Time
	// Unanswered, if set, is called once per Poll when GitHub has failed to
	// answer three times in a row (the wait goes on), so the caller can say so.
	Unanswered func()
}

const grantType = "urn:ietf:params:oauth:grant-type:device_code"

func (d Device) base() string {
	if d.BaseURL != "" {
		return strings.TrimRight(d.BaseURL, "/")
	}
	return "https://github.com"
}

func (d Device) post(ctx context.Context, path string, form url.Values, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, d.base()+path, strings.NewReader(form.Encode()))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	hc := d.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 30 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return transient{fmt.Errorf("couldn't reach GitHub: %w", err)}
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if err != nil {
		return transient{fmt.Errorf("couldn't read GitHub's answer: %w", err)}
	}
	if resp.StatusCode >= 500 || resp.StatusCode == http.StatusTooManyRequests || rateLimited(resp, b) {
		return transient{fmt.Errorf("GitHub answered HTTP %d; try again in a minute", resp.StatusCode)}
	}
	if err := json.Unmarshal(b, out); err != nil {
		return fmt.Errorf("GitHub's answer wasn't JSON (HTTP %d)", resp.StatusCode)
	}
	return nil
}

// rateLimited reports whether a 403 is GitHub's rate limit (primary: no
// requests left; secondary: said in the message) rather than a refusal.
func rateLimited(resp *http.Response, body []byte) bool {
	if resp.StatusCode != http.StatusForbidden {
		return false
	}
	return resp.Header.Get("X-Ratelimit-Remaining") == "0" ||
		strings.Contains(strings.ToLower(string(body)), "rate limit")
}

// Start asks GitHub for a code for this app. No scope is requested: the
// public profile is all Isometron needs.
func (d Device) Start(ctx context.Context, clientID string) (DeviceCode, error) {
	var dc DeviceCode
	var e struct {
		Error       string `json:"error"`
		Description string `json:"error_description"`
	}
	var raw json.RawMessage
	if err := d.post(ctx, "/login/device/code", url.Values{"client_id": {clientID}}, &raw); err != nil {
		return dc, err
	}
	_ = json.Unmarshal(raw, &e)
	if e.Error != "" {
		return dc, fmt.Errorf("GitHub refused to start a sign-in: %s", firstNonEmpty(e.Description, e.Error))
	}
	if err := json.Unmarshal(raw, &dc); err != nil || dc.DeviceCode == "" || dc.UserCode == "" {
		return dc, errors.New("GitHub's answer had no sign-in code")
	}
	if dc.Interval <= 0 {
		dc.Interval = 5
	}
	return dc, nil
}

// Poll waits for the person to approve the code, checking back at GitHub's
// interval (5 s longer after each "slow_down", and after every third network
// error, GitHub 5xx or rate limit in a row, which are waited out), and returns
// GitHub's access token. The code's lifetime is measured by the clock, so time
// spent waiting on a slow or dead network counts too. It ends with ErrDenied,
// ErrExpired, the context's error, or GitHub's own description of anything
// else. The token is only returned, never kept.
func (d Device) Poll(ctx context.Context, clientID string, dc DeviceCode) (string, error) {
	now := d.Now
	if now == nil {
		now = time.Now
	}
	interval := time.Duration(max(dc.Interval, 1)) * time.Second
	var deadline time.Time
	if dc.ExpiresIn > 0 {
		deadline = now().Add(time.Duration(dc.ExpiresIn) * time.Second)
	}
	form := url.Values{"client_id": {clientID}, "device_code": {dc.DeviceCode}, "grant_type": {grantType}}
	failures := 0
	told := false
	for {
		wait := interval
		if !deadline.IsZero() {
			wait = min(wait, max(deadline.Sub(now()), 0)) // don't sleep past expiry
		}
		if err := d.sleep(ctx, wait); err != nil {
			return "", err
		}
		if !deadline.IsZero() && !now().Before(deadline) {
			return "", ErrExpired
		}
		var a struct {
			AccessToken string `json:"access_token"`
			Error       string `json:"error"`
			Description string `json:"error_description"`
			Interval    int    `json:"interval"`
		}
		if err := d.post(ctx, "/login/oauth/access_token", form, &a); err != nil {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			var tr transient
			if !errors.As(err, &tr) {
				return "", err
			}
			// Keep waiting until the code expires; back off after every third
			// failure in a row so a struggling GitHub isn't hammered.
			if failures++; failures%3 == 0 {
				interval += 5 * time.Second
				if !told && d.Unanswered != nil {
					told = true
					d.Unanswered()
				}
			}
			continue
		}
		failures = 0
		switch a.Error {
		case "":
			if a.AccessToken == "" {
				return "", errors.New("GitHub's answer had no access token")
			}
			return a.AccessToken, nil
		case "authorization_pending":
		case "slow_down":
			interval += 5 * time.Second
			if a.Interval > 0 {
				interval = max(interval, time.Duration(a.Interval)*time.Second)
			}
		case "access_denied":
			return "", ErrDenied
		case "expired_token":
			return "", ErrExpired
		default:
			return "", fmt.Errorf("GitHub ended the sign-in: %s", firstNonEmpty(a.Description, a.Error))
		}
	}
}

func (d Device) sleep(ctx context.Context, dur time.Duration) error {
	if d.Sleep != nil {
		d.Sleep(dur)
		return ctx.Err()
	}
	t := time.NewTimer(dur)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func firstNonEmpty(xs ...string) string {
	for _, x := range xs {
		if x != "" {
			return x
		}
	}
	return ""
}
