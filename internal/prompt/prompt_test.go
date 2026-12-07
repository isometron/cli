package prompt

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

func TestConfirmInteractiveYes(t *testing.T) {
	var out bytes.Buffer
	if !Confirm(strings.NewReader("y\n"), &out, "Continue?", true, false, false) {
		t.Error("answer y should confirm")
	}
	if !strings.Contains(out.String(), "Continue? [y/N] ") {
		t.Errorf("prompt = %q", out.String())
	}
}

func TestConfirmInteractiveEmptyUsesDefault(t *testing.T) {
	var out bytes.Buffer
	if Confirm(strings.NewReader("\n"), &out, "Continue?", true, false, false) {
		t.Error("empty answer with default no should not confirm")
	}
	if !Confirm(strings.NewReader("\n"), &out, "Continue?", true, false, true) {
		t.Error("empty answer with default yes should confirm")
	}
	if !strings.Contains(out.String(), "[Y/n]") {
		t.Errorf("default-yes prompt should show [Y/n], got %q", out.String())
	}
}

func TestConfirmNonInteractiveUsesDefaultWithoutReading(t *testing.T) {
	in := strings.NewReader("y\n")
	var out bytes.Buffer
	if Confirm(in, &out, "Continue?", false, false, false) {
		t.Error("non-interactive should return the default (no)")
	}
	if in.Len() != len("y\n") {
		t.Error("non-interactive must not read input")
	}
}

func TestConfirmAssumeYesUsesDefault(t *testing.T) {
	var out bytes.Buffer
	if !Confirm(strings.NewReader(""), &out, "Continue?", true, true, true) {
		t.Error("--yes with default yes should confirm without asking")
	}
}

func TestDevNullIsNotATerminal(t *testing.T) {
	f, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if isTerminal(f) {
		t.Error("/dev/null is a character device but not a terminal; scripts with stdin </dev/null must be non-interactive")
	}
}
