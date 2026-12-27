package procs

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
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
