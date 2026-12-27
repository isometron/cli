package procs

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// api stands in for Ollama's or LM Studio's local API: path -> JSON answer.
func api(t *testing.T, path, body string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != path {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func withOllama(t *testing.T, base string) {
	old := ollamaBase
	ollamaBase = func() string { return base }
	t.Cleanup(func() { ollamaBase = old })
}

func withLMStudio(t *testing.T, base string) {
	old := lmStudioBase
	lmStudioBase = base
	t.Cleanup(func() { lmStudioBase = old })
}

func TestIdleOllamaIsNotAServer(t *testing.T) {
	withOllama(t, api(t, "/api/ps", `{"models":[]}`))
	if got := Serving(context.Background(), "Ollama"); got != NotServing {
		t.Errorf("Serving = %v, want NotServing", got)
	}
}

func TestOllamaWithModelIsAServer(t *testing.T) {
	withOllama(t, api(t, "/api/ps", `{"models":[{"name":"qwen3:4b","size":3000000000}]}`))
	if got := Serving(context.Background(), "Ollama"); got != IsServing {
		t.Errorf("Serving = %v, want IsServing", got)
	}
}

func TestUnreachableOllamaStillCounts(t *testing.T) {
	withOllama(t, "http://127.0.0.1:1")
	if got := Serving(context.Background(), "Ollama"); got != Unknown {
		t.Errorf("Serving = %v, want Unknown", got)
	}
	withOllama(t, api(t, "/api/ps", `not json`))
	if got := Serving(context.Background(), "Ollama"); got != Unknown {
		t.Errorf("unexpected answer: Serving = %v, want Unknown", got)
	}
}

func TestLMStudioLoadedState(t *testing.T) {
	withLMStudio(t, api(t, "/api/v0/models", `{"data":[{"id":"a","state":"not-loaded"},{"id":"b","state":"loaded"}]}`))
	if got := Serving(context.Background(), "LM Studio"); got != IsServing {
		t.Errorf("loaded: %v", got)
	}
	withLMStudio(t, api(t, "/api/v0/models", `{"data":[{"id":"a","state":"not-loaded"}]}`))
	if got := Serving(context.Background(), "LM Studio"); got != NotServing {
		t.Errorf("not loaded: %v", got)
	}
}

func TestServersThatAlwaysServe(t *testing.T) {
	for _, name := range []string{"llama-server", "vLLM"} {
		if got := Serving(context.Background(), name); got != IsServing {
			t.Errorf("%s: %v", name, got)
		}
	}
}

func TestOllamaHostSetting(t *testing.T) {
	for in, want := range map[string]string{
		"":                       "http://127.0.0.1:11434",
		"0.0.0.0":                "http://127.0.0.1:11434",
		"0.0.0.0:9999":           "http://127.0.0.1:9999",
		"127.0.0.1:11500":        "http://127.0.0.1:11500",
		"http://localhost:11434": "http://localhost:11434",
		// Port only: Ollama listens on 127.0.0.1 at that port.
		":12345": "http://127.0.0.1:12345",
		// Bare IPv6 addresses, with and without brackets.
		"::1":               "http://[::1]:11434",
		"[::1]":             "http://[::1]:11434",
		"[::1]:9999":        "http://[::1]:9999",
		"http://[::1]:9999": "http://[::1]:9999",
		"::":                "http://127.0.0.1:11434",
		"[::]:9999":         "http://127.0.0.1:9999",
		// Another machine: never asked (the local app ignores shell settings),
		// so the local default is checked instead.
		"gpubox.lan:11434":         "http://127.0.0.1:11434",
		"http://192.168.1.20:9999": "http://127.0.0.1:11434",
		"fe80::1":                  "http://127.0.0.1:11434",
		"[2001:db8::5]:9999":       "http://127.0.0.1:11434",
	} {
		t.Setenv("OLLAMA_HOST", in)
		if got := defaultOllamaBase(); got != want {
			t.Errorf("OLLAMA_HOST=%q: %q, want %q", in, got, want)
		}
	}
}

// countingTransport counts the requests sent through it.
type countingTransport struct {
	n    int
	next http.RoundTripper
}

func (c *countingTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	c.n++
	return c.next.RoundTrip(r)
}

// Every check goes through one shared client, so connections are reused
// rather than a new transport being built per call.
func TestServingChecksShareOneClient(t *testing.T) {
	ct := &countingTransport{next: http.DefaultTransport}
	old := localClient.Transport
	localClient.Transport = ct
	t.Cleanup(func() { localClient.Transport = old })
	withOllama(t, api(t, "/api/ps", `{"models":[]}`))
	withLMStudio(t, api(t, "/api/v0/models", `{"data":[]}`))
	Serving(context.Background(), "Ollama")
	Serving(context.Background(), "LM Studio")
	if ct.n != 2 {
		t.Errorf("requests through the shared client: %d, want 2", ct.n)
	}
}

func TestServingClientIsLocalOnly(t *testing.T) {
	tr, ok := localClient.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("transport is %T", localClient.Transport)
	}
	if tr.Proxy != nil {
		t.Error("the local check must never use a proxy")
	}
	if localClient.Timeout != time.Second {
		t.Errorf("timeout %v, want 1s", localClient.Timeout)
	}
}

// A cancelled context (Ctrl-C) ends the check at once.
func TestServingStopsWithContext(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-block:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(func() { close(block); srv.Close() })
	withOllama(t, srv.URL)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if got := Serving(ctx, "Ollama"); got != Unknown {
		t.Errorf("Serving = %v, want Unknown", got)
	}
	if d := time.Since(start); d > 500*time.Millisecond {
		t.Errorf("took %v after cancel", d)
	}
}
