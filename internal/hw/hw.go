// Package hw detects the machine's hardware and software without collecting
// anything identifying (no hostname, username, serial numbers or addresses).
package hw

import "fmt"

// GPU is one discrete GPU.
type GPU struct {
	Name        string
	MemoryBytes int64
}

// Machine describes the hardware and software a benchmark runs on.
// Empty strings mean "not applicable" and are written as null in result files.
type Machine struct {
	OSFamily    string // "darwin" or "linux"
	OS          string // "macOS", "Ubuntu", ...
	OSVersion   string
	Kernel      string // Linux only
	CPU         string
	AppleChip   string // Apple Silicon only
	Board       string // single-board computers only
	GPUDriver   string
	CUDAVersion string
	RAMBytes    int64
	GPUs        []GPU
	// CPULimit caps llama.cpp's threads (see CPULimit): the CPUs this process
	// may use, when fewer than the machine has; 0 for no cap. Not recorded in
	// result files (the threads actually used are).
	CPULimit int
}

const gib = 1 << 30

// Summary is a one-line description, e.g. "Apple M4 (16 GB)".
func (m Machine) Summary() string {
	switch {
	case m.AppleChip != "":
		return fmt.Sprintf("%s (%d GB)", m.AppleChip, gbRound(m.RAMBytes))
	case len(m.GPUs) == 1:
		return fmt.Sprintf("%s (%d GB)", m.GPUs[0].Name, gbRound(m.GPUs[0].MemoryBytes))
	case len(m.GPUs) > 1 && sameGPUs(m.GPUs):
		return fmt.Sprintf("%dx %s (%d GB each)", len(m.GPUs), m.GPUs[0].Name, gbRound(m.GPUs[0].MemoryBytes))
	case len(m.GPUs) > 1:
		s := ""
		for i, g := range m.GPUs {
			if i > 0 {
				s += " + "
			}
			s += fmt.Sprintf("%s (%d GB)", g.Name, gbRound(g.MemoryBytes))
		}
		return s
	default:
		name := m.CPU
		if m.Board != "" {
			name = m.Board
		}
		return fmt.Sprintf("%s (%d GB, CPU)", name, gbRound(m.RAMBytes))
	}
}

// gbRound converts bytes to whole GiB, rounding to nearest (a "24 GB" card
// reports slightly under 24 GiB).
func gbRound(b int64) int64 { return (b + gib/2) / gib }

func sameGPUs(gs []GPU) bool {
	for _, g := range gs[1:] {
		if g != gs[0] {
			return false
		}
	}
	return true
}
