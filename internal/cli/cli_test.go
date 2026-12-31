package cli

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
)

func init() {
	stdin = strings.NewReader("")
	isInteractive = func() bool { return false }
	listProcesses = func() (string, error) { return "", nil } // tests never see this machine's servers
}

func TestVersionCommand(t *testing.T) {
	var out, errb bytes.Buffer
	code := Main([]string{"version"}, &out, &errb)
	if code != 0 {
		t.Fatalf("exit code = %d, want 0 (stderr: %q)", code, errb.String())
	}
	if got, want := out.String(), "isometron dev (spec v0.2)\n"; got != want {
		t.Errorf("stdout = %q, want %q", got, want)
	}
}

func TestUnknownCommand(t *testing.T) {
	var out, errb bytes.Buffer
	code := Main([]string{"nope"}, &out, &errb)
	if code != 2 {
		t.Errorf("exit code = %d, want 2", code)
	}
	if !strings.Contains(errb.String(), "usage: isometron") {
		t.Errorf("stderr = %q, want it to contain %q", errb.String(), "usage: isometron")
	}
}

func TestModelsCommand(t *testing.T) {
	var out, errb bytes.Buffer
	if code := Main([]string{"models"}, &out, &errb); code != 0 {
		t.Fatalf("exit code = %d, want 0 (stderr: %q)", code, errb.String())
	}
	for _, want := range []string{
		"Machine: ",
		"FITS", "CACHED", "usable memory",
		"qwen3-4b", "qwen3.5-9b", "gpt-oss-20b", "qwen3.8-27b", "gemma4-26b-a4b", "gpt-oss-120b",
		"Qwen3-4B-Instruct-2507", "2.5 GB", "63.4 GB",
	} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output missing %q:\n%s", want, out.String())
		}
	}
}

func TestRunUnknownModel(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	var out, errb bytes.Buffer
	if code := Main([]string{"run", "--models", "nope"}, &out, &errb); code != 2 {
		t.Errorf("exit code = %d, want 2", code)
	}
	if !strings.Contains(errb.String(), `unknown model "nope"`) || !strings.Contains(errb.String(), "qwen3-4b") {
		t.Errorf("stderr should name the bad ID and list valid ones: %q", errb.String())
	}
}

func TestRunSkipsModelThatDoesNotFit(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	var out, errb bytes.Buffer
	code := Main([]string{"run", "--models", "gpt-oss-120b", "--no-update-check"}, &out, &errb)
	all := out.String() + errb.String()
	if !strings.Contains(all, "gpt-oss-120b likely won't fit") || !strings.Contains(all, "Skipping gpt-oss-120b") {
		t.Errorf("output should warn and skip:\n%s", all)
	}
	if code != 1 {
		t.Errorf("exit code = %d, want 1 (nothing left to run)", code)
	}
}

func TestRunChecksLlamaBenchBeforeDownloading(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin") // system tools only, no llama-bench
	t.Setenv("HTTPS_PROXY", "http://127.0.0.1:1")     // any download attempt fails fast
	var out, errb bytes.Buffer
	code := Main([]string{"run", "--models", "qwen3-4b", "--no-update-check"}, &out, &errb)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(errb.String(), "llama-bench not found") || !strings.Contains(errb.String(), "llama.cpp v1.2.0 (build b13368)") {
		t.Errorf("stderr should say llama-bench is missing and name the pinned build: %q", errb.String())
	}
	if all := strings.ToLower(out.String() + errb.String()); strings.Contains(all, "downloading") {
		t.Errorf("nothing should be downloaded without llama-bench:\n%s", all)
	}
}

// A mistyped --models-dir used to be ignored silently, so every model was
// downloaded again. It now stops the run before anything else happens.
func TestRunRefusesMissingModelsDir(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HTTPS_PROXY", "http://127.0.0.1:1")
	missing := filepath.Join(t.TempDir(), "modles")
	for _, args := range [][]string{
		{"run", "--models", "qwen3-4b", "--no-update-check", "--models-dir", missing},
		{"models", "--models-dir", missing},
	} {
		var out, errb bytes.Buffer
		if code := Main(args, &out, &errb); code != 2 {
			t.Errorf("%v: exit code = %d, want 2", args, code)
		}
		if !strings.Contains(errb.String(), "--models-dir "+missing+" is not a folder") {
			t.Errorf("%v: stderr = %q", args, errb.String())
		}
		if strings.Contains(strings.ToLower(out.String()), "downloading") {
			t.Errorf("%v: started downloading:\n%s", args, out.String())
		}
	}
}
