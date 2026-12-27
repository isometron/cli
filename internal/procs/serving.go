package procs

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// State says whether a server found in the process list is serving a model.
type State int

const (
	// Unknown: the app's API didn't answer, or answered something unexpected.
	Unknown State = iota
	// IsServing: a model is loaded (or the program only ever serves one).
	IsServing
	// NotServing: the app is open with no model loaded.
	NotServing
)

func (s State) String() string {
	return [...]string{"unknown", "serving", "not serving"}[s]
}

// The apps' local API addresses; variables so tests can point them elsewhere.
var (
	ollamaBase   = defaultOllamaBase
	lmStudioBase = "http://127.0.0.1:1234"
)

// defaultOllamaBase is the local Ollama's address: OLLAMA_HOST when set and on
// this machine (host, host:port, :port, a bare IPv6 address or a URL; 0.0.0.0
// or :: means listening everywhere, so ask 127.0.0.1), else 127.0.0.1:11434.
// Another machine is never asked.
func defaultOllamaBase() string {
	h := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if h == "" {
		return "http://127.0.0.1:11434"
	}
	if !strings.Contains(h, "://") {
		switch ip := net.ParseIP(h); {
		case ip != nil && strings.Contains(h, ":"):
			h = "[" + h + "]" // a bare IPv6 address, like "::1"
		case strings.HasPrefix(h, ":"):
			h = "127.0.0.1" + h // port only, as Ollama reads it
		}
		h = "http://" + h
	}
	u, err := url.Parse(h)
	if err != nil || u.Hostname() == "" {
		return "http://127.0.0.1:11434"
	}
	host, port := u.Hostname(), u.Port()
	ip := net.ParseIP(host)
	switch {
	case host == "0.0.0.0" || host == "::":
		host = "127.0.0.1"
	case host != "localhost" && (ip == nil || !ip.IsLoopback()):
		// Another machine: never ask it. The local Ollama app doesn't read shell
		// settings, so check the local default instead.
		return "http://127.0.0.1:11434"
	}
	if port == "" {
		port = "11434"
	}
	return u.Scheme + "://" + net.JoinHostPort(host, port)
}

// Serving asks a found app whether it has a model loaded, waiting at most a
// second. llama-server and vLLM always count: they run only to serve a model.
func Serving(ctx context.Context, name string) State {
	switch name {
	case "Ollama":
		var ps struct {
			Models *[]json.RawMessage `json:"models"`
		}
		if !getJSON(ctx, ollamaBase()+"/api/ps", &ps) || ps.Models == nil {
			return Unknown
		}
		if len(*ps.Models) > 0 {
			return IsServing
		}
		return NotServing
	case "LM Studio":
		var list struct {
			Data *[]struct {
				State string `json:"state"`
			} `json:"data"`
		}
		if !getJSON(ctx, lmStudioBase+"/api/v0/models", &list) || list.Data == nil {
			return Unknown
		}
		for _, m := range *list.Data {
			if m.State == "loaded" {
				return IsServing
			}
		}
		return NotServing
	}
	return IsServing
}

// localClient asks the apps' local APIs: one shared client so connections are
// reused, never through a proxy (the addresses are on this machine), and never
// waiting more than a second.
var localClient = &http.Client{Transport: &http.Transport{Proxy: nil}, Timeout: time.Second}

// getJSON fetches a small local JSON answer; false on any trouble.
func getJSON(ctx context.Context, address string, out any) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return false
	}
	resp, err := localClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return err == nil && json.Unmarshal(b, out) == nil
}
