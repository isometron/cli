package fit

import (
	"testing"

	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
)

func model(t *testing.T, id string) spec.Model {
	t.Helper()
	m, ok := spec.ByID(id)
	if !ok {
		t.Fatalf("unknown model %q", id)
	}
	return m
}

func check(t *testing.T, usable int64, fits, doesNotFit []string) {
	t.Helper()
	for _, id := range fits {
		if !Fits(model(t, id), usable) {
			t.Errorf("%s should fit in %d bytes", id, usable)
		}
	}
	for _, id := range doesNotFit {
		if Fits(model(t, id), usable) {
			t.Errorf("%s should not fit in %d bytes", id, usable)
		}
	}
}

func TestAppleM4With16GB(t *testing.T) {
	m := hw.Machine{AppleChip: "Apple M4", RAMBytes: 17179869184}
	usable := UsableMemory(m)
	if usable != 12884901888 {
		t.Fatalf("usable = %d, want 12884901888 (75%% of 16 GiB)", usable)
	}
	check(t, usable, []string{"qwen3-4b", "qwen3.5-9b"}, []string{"gpt-oss-20b", "qwen3.8-27b", "gemma4-26b-a4b", "gpt-oss-120b"})
}

func TestTwoRTX3090s(t *testing.T) {
	m := hw.Machine{RAMBytes: 256 * gib, GPUs: []hw.GPU{{Name: "RTX 3090", MemoryBytes: 24 * gib}, {Name: "RTX 3090", MemoryBytes: 24 * gib}}}
	usable := UsableMemory(m)
	if usable != 48*gib {
		t.Fatalf("usable = %d, want %d (sum of VRAM, not system RAM)", usable, 48*gib)
	}
	check(t, usable, []string{"qwen3.8-27b", "gemma4-26b-a4b"}, []string{"gpt-oss-120b"})
}

func TestCPUOnlyPiWith8GB(t *testing.T) {
	m := hw.Machine{CPU: "Raspberry Pi 5 Model B Rev 1.0", RAMBytes: 8 * gib}
	usable := UsableMemory(m)
	if usable != 6*gib {
		t.Fatalf("usable = %d, want %d (RAM minus 2 GiB)", usable, 6*gib)
	}
	check(t, usable, []string{"qwen3-4b"}, []string{"qwen3.5-9b"})
}

func TestTinyMachineHasNoNegativeMemory(t *testing.T) {
	if got := UsableMemory(hw.Machine{RAMBytes: 1 * gib}); got != 0 {
		t.Errorf("usable = %d, want 0", got)
	}
}
