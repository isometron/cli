package update

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

var now = time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

// fakeGitHub serves a latest release whose metadata.json says cliVersion/specVersion.
func fakeGitHub(t *testing.T, cliVersion, specVersion string, delay time.Duration) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	mux := http.NewServeMux()
	var srv *httptest.Server
	mux.HandleFunc("/repos/isometron/cli/releases/latest", func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		select {
		case <-time.After(delay):
		case <-r.Context().Done():
			return
		}
		fmt.Fprintf(w, `{"tag_name":"v%s","html_url":"https://github.com/isometron/cli/releases/tag/v%s",
			"assets":[{"name":"isometron_%s_darwin_arm64.tar.gz","browser_download_url":"%s/x.tar.gz"},
			{"name":"metadata.json","browser_download_url":"%s/dl/metadata.json"}]}`,
			cliVersion, cliVersion, cliVersion, srv.URL, srv.URL)
	})
	mux.HandleFunc("/dl/metadata.json", func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		fmt.Fprintf(w, `{"cli_version":%q,"spec_version":%q}`, cliVersion, specVersion)
	})
	srv = httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, &calls
}

func TestNewerVersionGivesNotice(t *testing.T) {
	srv, _ := fakeGitHub(t, "0.2.0", "0.1", 0)
	n, err := Check(context.Background(), "0.1.0", srv.URL, t.TempDir(), now)
	if err != nil {
		t.Fatal(err)
	}
	if n == nil || n.Latest != "0.2.0" || n.LatestSpec != "0.1" || n.URL != "https://github.com/isometron/cli/releases/tag/v0.2.0" {
		t.Errorf("notice = %+v", n)
	}
}

func TestSameOrOlderVersionGivesNil(t *testing.T) {
	for _, latest := range []string{"0.1.0", "0.0.9"} {
		srv, _ := fakeGitHub(t, latest, "0.1", 0)
		if n, _ := Check(context.Background(), "0.1.0", srv.URL, t.TempDir(), now); n != nil {
			t.Errorf("latest %s: notice = %+v, want nil", latest, n)
		}
	}
}

func TestVersionCompareIsNumeric(t *testing.T) {
	srv, _ := fakeGitHub(t, "0.10.0", "0.1", 0)
	if n, _ := Check(context.Background(), "0.9.0", srv.URL, t.TempDir(), now); n == nil {
		t.Error("0.10.0 should be newer than 0.9.0")
	}
}

func TestSlowServerIsSilent(t *testing.T) {
	srv, _ := fakeGitHub(t, "0.2.0", "0.1", 3*time.Second)
	start := time.Now()
	n, err := Check(context.Background(), "0.1.0", srv.URL, t.TempDir(), now)
	if took := time.Since(start); took > 2500*time.Millisecond {
		t.Errorf("Check took %v, want about 2s", took)
	}
	if n != nil || err != nil {
		t.Errorf("notice = %+v, err = %v; want nil, nil", n, err)
	}
}

func TestUnreachableServerIsSilent(t *testing.T) {
	n, err := Check(context.Background(), "0.1.0", "http://127.0.0.1:1", t.TempDir(), now)
	if n != nil || err != nil {
		t.Errorf("notice = %+v, err = %v; want nil, nil", n, err)
	}
}

func TestCachedFor24Hours(t *testing.T) {
	srv, calls := fakeGitHub(t, "0.2.0", "0.1", 0)
	dir := t.TempDir()
	if n, _ := Check(context.Background(), "0.1.0", srv.URL, dir, now); n == nil {
		t.Fatal("first check should give a notice")
	}
	first := calls.Load()

	n, _ := Check(context.Background(), "0.1.0", srv.URL, dir, now.Add(23*time.Hour))
	if calls.Load() != first {
		t.Error("a check within 24 hours should not make a request")
	}
	if n == nil || n.Latest != "0.2.0" {
		t.Errorf("cached notice = %+v", n)
	}
	if n, _ := Check(context.Background(), "0.2.0", srv.URL, dir, now.Add(23*time.Hour)); n != nil {
		t.Errorf("after upgrading to 0.2.0, the cached 0.2.0 notice should not show: %+v", n)
	}

	Check(context.Background(), "0.1.0", srv.URL, dir, now.Add(25*time.Hour))
	if calls.Load() == first {
		t.Error("a check after 24 hours should make a request")
	}
}

func TestDifferentSpecVersion(t *testing.T) {
	srv, _ := fakeGitHub(t, "0.3.0", "0.2", 0)
	n, _ := Check(context.Background(), "0.1.0", srv.URL, t.TempDir(), now)
	if n == nil || n.LatestSpec != "0.2" {
		t.Errorf("notice = %+v, want LatestSpec 0.2", n)
	}
}

func TestDevBuildSkipsCheck(t *testing.T) {
	srv, calls := fakeGitHub(t, "0.2.0", "0.1", 0)
	if n, _ := Check(context.Background(), "dev", srv.URL, t.TempDir(), now); n != nil || calls.Load() != 0 {
		t.Errorf("dev build: notice = %+v, requests = %d; want nil, 0", n, calls.Load())
	}
}
