package result

import (
	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
)

// Flag, warning and note names, as written in result files.
const (
	FlagCPUFallback = "cpu_fallback"
	WarnUnstable    = "unstable"
	// Notes label one measurement (one metric at one depth).
	NoteUnstable = "unstable"
	NoteSlowed   = "slowed_during_measurement"
)

// unstableRatio: a metric is unstable when the standard deviation of repeats
// 3-7 is more than this fraction of their median (spec v0.2 section 10).
const unstableRatio = 0.10

// slowedRatio: repeat 7 more than 5% below repeat 3 (with repeats 6 and 7
// both below repeats 3 and 4) means the machine slowed during the
// measurement (spec v0.2 section 10).
const slowedRatio = 0.95

// Checks applies the spec's validity checks that the CLI can run on its own.
// Flags hold a result for review; warnings label it. Both are never nil.
//
// cpu_fallback: the machine has a GPU (discrete or Apple Silicon) but the
// runtime used the CPU backend or did not offload every layer.
// unstable: any metric at any depth is unstable (see MetricNotes); each
// such metric also carries the note.
func Checks(machine hw.Machine, observed *bench.Observed, results []bench.DepthResult) (flags, warnings []string) {
	flags, warnings = []string{}, []string{}

	hasGPU := len(machine.GPUs) > 0 || machine.AppleChip != ""
	partial := observed != nil && !observed.LayersUnknown && observed.LayersOffloaded < observed.LayersTotal
	if hasGPU && observed != nil && (observed.Backend == "CPU" || partial) {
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

// unstable: the standard deviation of repeats 3-7 is more than 10% of their
// median. It reads the samples rather than the stored figures, so the rule
// never depends on how they were computed.
func unstable(m *bench.Metric) bool {
	if m == nil {
		return false
	}
	if len(m.SamplesTPS) == 0 {
		return m.StddevTPS > unstableRatio*m.MedianTPS
	}
	kept := bench.Kept(m.SamplesTPS)
	return bench.SampleStddev(kept) > unstableRatio*bench.Median(kept)
}

// slowed: a steady slide within one measurement of 7 repeats: repeat 7 more
// than 5% below repeat 3, and repeats 6 and 7 both below repeats 3 and 4.
func slowed(m *bench.Metric) bool {
	if m == nil || len(m.SamplesTPS) != 7 {
		return false
	}
	r3, r4, r6, r7 := m.SamplesTPS[2], m.SamplesTPS[3], m.SamplesTPS[5], m.SamplesTPS[6]
	return r7 < slowedRatio*r3 && r6 < r3 && r6 < r4 && r7 < r3 && r7 < r4
}

// MetricNotes are the notes for one measurement: "unstable" (published with
// the label, excluded from comparisons) and "slowed_during_measurement"
// (shown with it, compared as normal). Never nil.
func MetricNotes(m *bench.Metric) []string {
	notes := []string{}
	if unstable(m) {
		notes = append(notes, NoteUnstable)
	}
	if slowed(m) {
		notes = append(notes, NoteSlowed)
	}
	return notes
}
