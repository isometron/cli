// Package summary formats benchmark results as a table for the terminal.
package summary

import (
	"fmt"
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
//	Apple M4 (16 GB) · llama.cpp 1.1.1-dev b13041 (Metal) · spec v0.1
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
				fmt.Fprintf(tw, "%s\t%s\tdid not fit\n", r.ModelID, DepthLabel(d.Depth))
			default:
				fmt.Fprintf(tw, "%s\t%s\terror: %s\n", r.ModelID, DepthLabel(d.Depth), d.Reason)
			}
		}
	}
	tw.Flush()
	return b.String()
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
