// Package update checks GitHub for a newer CLI release. It sends nothing about
// the user: two anonymous GET requests (the latest release, then its
// metadata.json), at most once every 24 hours. Every failure is silent.
package update

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// DefaultAPIBase is GitHub's REST API.
const DefaultAPIBase = "https://api.github.com"

const (
	timeout  = 2 * time.Second
	cacheTTL = 24 * time.Hour
)

// Notice describes a newer release.
type Notice struct {
	Latest     string `json:"latest"`
	LatestSpec string `json:"latest_spec"`
	URL        string `json:"url"`
}

type cacheEntry struct {
	CheckedAt time.Time `json:"checked_at"`
	Notice
}

// Check returns a Notice when a release newer than current exists, or nil.
// It never returns an error that should stop the CLI: any problem (offline,
// slow, unexpected response) gives nil, nil. "dev" builds are never checked.
func Check(ctx context.Context, current, apiBase, cacheDir string, now time.Time) (*Notice, error) {
	if current == "dev" || current == "" {
		return nil, nil
	}
	cachePath := filepath.Join(cacheDir, "update.json")

	var latest Notice
	if c, ok := readCache(cachePath); ok && now.Sub(c.CheckedAt) < cacheTTL && now.Sub(c.CheckedAt) >= 0 {
		latest = c.Notice
	} else {
		n, err := fetch(ctx, apiBase)
		if err != nil {
			return nil, nil
		}
		latest = n
		writeCache(cachePath, cacheEntry{CheckedAt: now, Notice: latest})
	}

	if newer(latest.Latest, current) {
		return &latest, nil
	}
	return nil, nil
}

func fetch(ctx context.Context, apiBase string) (Notice, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var release struct {
		TagName string `json:"tag_name"`
		HTMLURL string `json:"html_url"`
		Assets  []struct {
			Name string `json:"name"`
			URL  string `json:"browser_download_url"`
		} `json:"assets"`
	}
	if err := getJSON(ctx, strings.TrimRight(apiBase, "/")+"/repos/isometron/cli/releases/latest", &release); err != nil {
		return Notice{}, err
	}
	metaURL := ""
	for _, a := range release.Assets {
		if a.Name == "metadata.json" {
			metaURL = a.URL
		}
	}
	if metaURL == "" {
		return Notice{}, fmt.Errorf("release %s has no metadata.json", release.TagName)
	}
	var meta struct {
		CLIVersion  string `json:"cli_version"`
		SpecVersion string `json:"spec_version"`
	}
	if err := getJSON(ctx, metaURL, &meta); err != nil {
		return Notice{}, err
	}
	if meta.CLIVersion == "" {
		return Notice{}, fmt.Errorf("metadata.json has no cli_version")
	}
	return Notice{Latest: meta.CLIVersion, LatestSpec: meta.SpecVersion, URL: release.HTMLURL}, nil
}

func getJSON(ctx context.Context, url string, v any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "isometron-cli")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

func readCache(path string) (cacheEntry, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return cacheEntry{}, false
	}
	var c cacheEntry
	if json.Unmarshal(b, &c) != nil || c.Latest == "" {
		return cacheEntry{}, false
	}
	return c, true
}

func writeCache(path string, c cacheEntry) {
	b, err := json.Marshal(c)
	if err != nil {
		return
	}
	if os.MkdirAll(filepath.Dir(path), 0o755) == nil {
		_ = os.WriteFile(path, b, 0o644)
	}
}

// newer reports whether version a is newer than b, comparing dot-separated
// numbers ("0.10.0" > "0.9.0"). A leading "v" is ignored. Unparseable input
// is never newer.
func newer(a, b string) bool {
	pa, okA := parse(a)
	pb, okB := parse(b)
	if !okA || !okB {
		return false
	}
	for i := 0; i < max(len(pa), len(pb)); i++ {
		var x, y int
		if i < len(pa) {
			x = pa[i]
		}
		if i < len(pb) {
			y = pb[i]
		}
		if x != y {
			return x > y
		}
	}
	return false
}

func parse(v string) ([]int, bool) {
	v = strings.TrimPrefix(v, "v")
	if i := strings.IndexAny(v, "-+"); i >= 0 {
		v = v[:i] // ignore pre-release and build suffixes
	}
	var out []int
	for _, p := range strings.Split(v, ".") {
		n, err := strconv.Atoi(p)
		if err != nil {
			return nil, false
		}
		out = append(out, n)
	}
	return out, len(out) > 0
}
