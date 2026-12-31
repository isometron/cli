// Package summary formats benchmark results as a table for the terminal.
package summary

import (
	"fmt"
	"math"
	"strings"
	"text/tabwriter"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
)

// Row is one model's results. Backend is the backend the runtime used
// ("" when no depth ran).
type Row struct {
	ModelID string
	Backend string
	Results []bench.DepthResult
}

// Table returns a header line followed by one line per model and depth, e.g.
//
//	Apple M4 (16 GB) · llama.cpp 1.2.0 b13368 (Metal) · spec v0.2
//
//	MODEL      DEPTH  PP (tok/s)  TG (tok/s)
//	qwen3-4b   0      312 ± 2     35.8 ± 0.1
func Table(machine hw.Machine, build bench.Build, rows []Row) string {
	backend := "unknown backend"
	for _, r := range rows {
		if r.Backend != "" {
			backend = r.Backend
			break
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "%s · llama.cpp %s b%d (%s) · spec v%s\n\n", machine.Summary(), build.Version, build.Number, backend, spec.Version)

	tw := tabwriter.NewWriter(&b, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODEL\tDEPTH\tPP (tok/s)\tTG (tok/s)")
	for _, r := range rows {
		for _, d := range r.Results {
			switch d.Status {
			case "ok":
				fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n", r.ModelID, DepthLabel(d.Depth), FormatMetric(d.PP), FormatMetric(d.TG))
			case "did_not_fit":
				fmt.Fprintf(tw, "%s\t%s\t%s\n", r.ModelID, DepthLabel(d.Depth), DidNotFit(d))
			default:
				fmt.Fprintf(tw, "%s\t%s\terror: %s\n", r.ModelID, DepthLabel(d.Depth), d.Reason)
			}
		}
	}
	tw.Flush()
	return b.String()
}

// DidNotFit describes a "did_not_fit" depth: "did not fit" when it was
// attempted, or, when predicted, "didn't fit (predicted: needs ~8.1 GB, ~6.4
// GB usable)" with the memory needed (without the margin) and usable.
func DidNotFit(d bench.DepthResult) string {
	if !d.Predicted {
		return "did not fit"
	}
	gb := func(mib int64) float64 { return float64(mib) * (1 << 20) / 1e9 }
	return fmt.Sprintf("didn't fit (predicted: needs ~%.1f GB, ~%.1f GB usable)", gb(d.NeedMiB), gb(d.UsableMiB))
}

// DepthLabel shows 8192 as "8K" and 32768 as "32K".
func DepthLabel(depth int) string {
	if depth >= 1024 && depth%1024 == 0 {
		return fmt.Sprintf("%dK", depth/1024)
	}
	return fmt.Sprint(depth)
}

// FormatMetric shows "median ± stddev": whole numbers from 100 tok/s up,
// one decimal below that.
func FormatMetric(m *bench.Metric) string {
	if m == nil {
		return "-"
	}
	if m.MedianTPS >= 100 {
		return fmt.Sprintf("%.0f ± %.0f", m.MedianTPS, m.StddevTPS)
	}
	return fmt.Sprintf("%.1f ± %.1f", m.MedianTPS, m.StddevTPS)
}

// formatTPS shows a speed like FormatMetric does, without the ±.
func formatTPS(v float64) string {
	if v >= 100 {
		return fmt.Sprintf("%.0f", v)
	}
	return fmt.Sprintf("%.1f", v)
}

// SustainedLine is the summary's line for the sustained test, e.g.
// "Sustained writing speed: 30.7 t/s after 10 minutes (−16%)", or "(no
// change)" when the change rounds to 0%.
func SustainedLine(s bench.SustainedResult) string {
	change := -s.DropPct
	var shown string
	switch r := math.Round(change); {
	case r == 0:
		shown = "no change"
	case r < 0:
		shown = fmt.Sprintf("−%.0f%%", -r)
	default:
		shown = fmt.Sprintf("+%.0f%%", r)
	}
	return fmt.Sprintf("Sustained writing speed: %s t/s after %d minutes (%s)",
		formatTPS(s.SustainedTPS), int(math.Round(s.DurationS/60)), shown)
}
