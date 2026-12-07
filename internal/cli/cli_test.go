package cli

import (
	"bytes"
	"strings"
	"testing"
)

func TestVersionCommand(t *testing.T) {
	var out, errb bytes.Buffer
	code := Main([]string{"version"}, &out, &errb)
	if code != 0 {
		t.Fatalf("exit code = %d, want 0 (stderr: %q)", code, errb.String())
	}
	if got, want := out.String(), "isometron dev (spec v0.1)\n"; got != want {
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
