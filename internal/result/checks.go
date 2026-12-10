package result

import (
	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
)

// Spec v0.1 flag and warning names, as written in result files.
const (
	FlagCPUFallback = "cpu_fallback"
	WarnUnstable    = "unstable"
)

// unstableRatio: a metric is unstable when its standard deviation is more than
// this fraction of its median (spec section 8).
const unstableRatio = 0.10

// Checks applies the spec's validity checks that the CLI can run on its own.
// Flags hold a result for review; warnings label it. Both are never nil.
//
// cpu_fallback: the machine has a GPU (discrete or Apple Silicon) but the
// runtime used the CPU backend or did not offload every layer.
// unstable: any metric at any depth has stddev > 10% of its median.
func Checks(machine hw.Machine, observed *bench.Observed, results []bench.DepthResult) (flags, warnings []string) {
	flags, warnings = []string{}, []string{}

	hasGPU := len(machine.GPUs) > 0 || machine.AppleChip != ""
	if hasGPU && observed != nil && (observed.Backend == "CPU" || observed.LayersOffloaded < observed.LayersTotal) {
		flags = append(flags, FlagCPUFallback)
	}

	for _, r := range results {
		if r.Status == "ok" && (unstable(r.PP) || unstable(r.TG)) {
			warnings = append(warnings, WarnUnstable)
			break
		}
	}
	return flags, warnings
}

func unstable(m *bench.Metric) bool {
	return m != nil && m.StddevTPS > unstableRatio*m.MedianTPS
}
