// Package fit decides which standard models are likely to fit a machine, so
// the default run never downloads a model that cannot load.
package fit

import (
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
)

const (
	mib = 1 << 20
	gib = 1 << 30
)

// estimatedCacheBytesPerToken estimates the context cache per token of depth
// for a model whose memory need isn't measured yet. It is the smallest seen
// among the standard models in v0.1 logs (gpt-oss-20b, ~24 KiB; qwen3-4b is
// 144 KiB), so the estimate only skips a depth that cannot fit.
const estimatedCacheBytesPerToken = 24 << 10

// UsableMemory is the memory a model can use: total VRAM on NVIDIA machines,
// 75% of unified memory on Apple Silicon (macOS limits GPU memory), and
// system RAM minus 2 GiB on CPU-only machines.
func UsableMemory(m hw.Machine) int64 {
	switch {
	case len(m.GPUs) > 0:
		var total int64
		for _, g := range m.GPUs {
			total += g.MemoryBytes
		}
		return total
	case m.AppleChip != "":
		return m.RAMBytes * 3 / 4
	default:
		return max(m.RAMBytes-2*gib, 0)
	}
}

// Required is the memory a model needs under the fit rule: its file size plus
// 10%, plus 1 GiB for the KV cache and runtime overhead.
func Required(model spec.Model) int64 {
	return model.GGUF.SizeBytes*11/10 + gib
}

// Fits reports whether model is likely to load in usable bytes: whether its
// depth-0 need fits (the model-selection rule).
func Fits(model spec.Model, usable int64) bool {
	fits, _, _ := DepthFits(model, 0, usable)
	return fits
}

// DepthFits reports whether model fits at depth in usable bytes (spec v0.2
// section 6), with the need and the usable memory in MiB as the result file
// records them. The need is the published memory needed at that depth, and
// it fits when the need plus a 10% margin is at most the usable memory; the
// margin is only in the comparison. When the need isn't measured yet (0 or
// missing), it is Required plus an estimated context cache for the depth,
// with no further margin.
func DepthFits(model spec.Model, depth int, usable int64) (fits bool, needMiB, usableMiB int64) {
	if measured := model.MemoryNeededMiB[depth]; measured > 0 {
		withMargin := (measured*11 + 9) / 10 * mib // +10%, rounded up to a MiB
		return withMargin <= usable, measured, usable / mib
	}
	need := Required(model) + int64(depth)*estimatedCacheBytesPerToken
	return need <= usable, (need + mib - 1) / mib, usable / mib
}
