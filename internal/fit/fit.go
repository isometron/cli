// Package fit decides which standard models are likely to fit a machine, so
// the default run never downloads a model that cannot load.
package fit

import (
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
)

const gib = 1 << 30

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

// Fits reports whether model is likely to load in usable bytes.
func Fits(model spec.Model, usable int64) bool {
	return Required(model) <= usable
}
