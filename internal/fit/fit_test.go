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

// A measured memory need (spec v0.2 section 6) plus the 10% margin decides
// whether a depth fits; the need reported is the published figure, without
// the margin (spec section 3: the result records the memory needed).
func TestDepthFitsMeasured(t *testing.T) {
	m := model(t, "qwen3-4b")
	m.MemoryNeededMiB = map[int]int64{0: 3090, 8192: 4258, 32768: 7762}
	usable := int64(6 * gib) // a Raspberry Pi 5 with 8 GB
	for depth, want := range map[int]struct {
		fits bool
		need int64
	}{0: {true, 3090}, 8192: {true, 4258}, 32768: {false, 7762}} {
		fits, need, u := DepthFits(m, depth, usable)
		if fits != want.fits || need != want.need || u != 6144 {
			t.Errorf("depth %d: fits %v, need %d MiB, usable %d MiB; want %v, %d, 6144", depth, fits, need, u, want.fits, want.need)
		}
	}
	// The margin is only in the comparison: 8,000 MiB usable is more than the
	// 7,762 MiB needed at 32K, but less than 7,762 + 10% (8,539).
	if fits, need, u := DepthFits(m, 32768, 8000*mib); fits || need != 7762 || u != 8000 {
		t.Errorf("8000 MiB at 32K: fits %v, need %d, usable %d; want false, 7762, 8000", fits, need, u)
	}
	if fits, _, _ := DepthFits(m, 32768, 8539*mib); !fits {
		t.Error("8539 MiB at 32K should fit (7,762 + 10%)")
	}
}

// Not yet measured (0): today's rule (file + 10% + 1 GiB) plus an estimated
// context cache that grows with depth. At depth 0 that is exactly today's rule.
func TestUnmeasuredFallsBackToEstimate(t *testing.T) {
	m := model(t, "qwen3-4b")
	m.MemoryNeededMiB = map[int]int64{0: 0, 8192: 0, 32768: 0}
	_, need0, _ := DepthFits(m, 0, 64*gib)
	if want := (Required(m) + mib - 1) / mib; need0 != want {
		t.Errorf("depth 0 need = %d MiB, want today's rule %d MiB", need0, want)
	}
	_, need32, _ := DepthFits(m, 32768, 64*gib)
	if want := need0 + 32768*estimatedCacheBytesPerToken/mib; need32 != want || need32 <= need0 {
		t.Errorf("32K need = %d MiB, want %d (depth 0 plus the estimated cache)", need32, want)
	}
	// Missing from the map counts as not measured too.
	m.MemoryNeededMiB = nil
	if _, n, _ := DepthFits(m, 32768, 64*gib); n != need32 {
		t.Errorf("nil map: need %d, want %d", n, need32)
	}
	// Fits keeps today's model-selection rule: the depth-0 need.
	if Fits(m, Required(m)-1) || !Fits(m, Required(m)) {
		t.Error("Fits must match the depth-0 need")
	}
}

// With the measured figures (spec v0.2 section 6, reference runs on the M4
// MacBook Air and an A100), qwen3-4b at 32K needs 7,762 MiB (~8.1 GB) + 10%:
// a Raspberry Pi 5 8 GB skips it as "did not fit (predicted)" instead of
// spending two hours before the system kills it; a 16 GB Mac runs it.
func TestDepthFitsWithMeasuredFigures(t *testing.T) {
	q := model(t, "qwen3-4b")
	if q.MemoryNeededMiB[32768] != 7762 {
		t.Fatalf("qwen3-4b 32K = %d MiB, want 7762", q.MemoryNeededMiB[32768])
	}
	pi := UsableMemory(hw.Machine{Board: "Raspberry Pi 5 Model B Rev 1.1", RAMBytes: 8255872 << 10}) // its /proc/meminfo
	fits, need, usable := DepthFits(q, 32768, pi)
	if fits || need != 7762 || usable != 6014 {
		t.Errorf("Pi 5 8 GB at 32K: fits %v, need %d MiB, usable %d MiB; want false, 7762, 6014", fits, need, usable)
	}
	if fits, _, _ := DepthFits(q, 8192, pi); !fits {
		t.Error("Pi 5 8 GB at 8K should fit (4,258 MiB + 10%)")
	}
	mac := UsableMemory(hw.Machine{AppleChip: "Apple M4", RAMBytes: 16 << 30})
	if fits, _, _ := DepthFits(q, 32768, mac); !fits {
		t.Error("16 GB Mac at 32K should fit")
	}
	// The largest standard model on a 24 GB card: Qwen3.8-27B at 32K needs
	// 19,266 MiB (+ 10% = 21,193 MiB, which fits).
	if fits, need, _ := DepthFits(model(t, "qwen3.8-27b"), 32768, 24*gib); !fits || need != 19266 {
		t.Errorf("qwen3.8-27b on 24 GiB at 32K: fits %v, need %d", fits, need)
	}
}
