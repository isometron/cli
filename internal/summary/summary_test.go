package summary

import (
	"strings"
	"testing"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
)

func TestTableFormat(t *testing.T) {
	m4 := hw.Machine{CPU: "Apple M4", AppleChip: "Apple M4", RAMBytes: 17179869184}
	build := bench.Build{Version: "1.1.1-dev", Number: 13034, Commit: "abc1234"}
	rows := []Row{{
		ModelID: "qwen3-4b",
		Backend: "Metal",
		Results: []bench.DepthResult{
			{Depth: 0, Status: "ok", PP: &bench.Metric{MedianTPS: 612.4, StddevTPS: 3.9}, TG: &bench.Metric{MedianTPS: 35.84, StddevTPS: 0.12}},
			{Depth: 8192, Status: "ok", PP: &bench.Metric{MedianTPS: 401.6, StddevTPS: 1.2}, TG: &bench.Metric{MedianTPS: 28.1, StddevTPS: 0.3}},
			{Depth: 32768, Status: "did_not_fit", Reason: "out of memory"},
		},
	}, {
		ModelID: "qwen3.5-9b",
		Results: []bench.DepthResult{{Depth: 0, Status: "error", Reason: "llama-bench exited with status 3"}},
	}}
	got := Table(m4, build, rows)
	t.Log("\n" + got)

	lines := strings.Split(got, "\n")
	if want := "Apple M4 (16 GB) · llama.cpp 1.1.1-dev b13034 (Metal) · spec v0.2"; lines[0] != want {
		t.Errorf("header = %q, want %q", lines[0], want)
	}
	for _, want := range []string{"612 ± 4", "35.8 ± 0.1", "402 ± 1", "did not fit", "error: llama-bench exited with status 3"} {
		if !strings.Contains(got, want) {
			t.Errorf("table lacks %q", want)
		}
	}
	for _, label := range []string{" 0 ", " 8K ", " 32K "} {
		if !strings.Contains(got, label) {
			t.Errorf("table lacks depth label %q", strings.TrimSpace(label))
		}
	}
	if strings.Contains(got, "8192") || strings.Contains(got, "32768") {
		t.Error("depths should be labelled 8K and 32K, not raw token counts")
	}
}

func TestFormatMetric(t *testing.T) {
	for _, tt := range []struct {
		median, sd float64
		want       string
	}{
		{612.4, 3.9, "612 ± 4"},
		{100, 0.4, "100 ± 0"},
		{35.84, 0.12, "35.8 ± 0.1"},
		{9.96, 1.05, "10.0 ± 1.1"},
	} {
		if got := FormatMetric(&bench.Metric{MedianTPS: tt.median, StddevTPS: tt.sd}); got != tt.want {
			t.Errorf("FormatMetric(%v, %v) = %q, want %q", tt.median, tt.sd, got, tt.want)
		}
	}
}

func TestSustainedLine(t *testing.T) {
	s := bench.SustainedResult{DurationS: 600.4, SustainedTPS: 30.71, DropPct: 15.9}
	if got, want := SustainedLine(s), "Sustained writing speed: 30.7 t/s after 10 minutes (−16%)"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	s = bench.SustainedResult{DurationS: 601, SustainedTPS: 158.1, DropPct: -2.6}
	if got, want := SustainedLine(s), "Sustained writing speed: 158 t/s after 10 minutes (+3%)"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	// A drop that rounds to 0% reads "no change", not "+0%" (the A100 went
	// from 198.4 to 198.7 t/s over 10 minutes).
	for _, drop := range []float64{0, -0.2, 0.4} {
		s = bench.SustainedResult{DurationS: 601, SustainedTPS: 150.2, DropPct: drop}
		if got, want := SustainedLine(s), "Sustained writing speed: 150 t/s after 10 minutes (no change)"; got != want {
			t.Errorf("drop %v: got %q, want %q", drop, got, want)
		}
	}
}

// Spec v0.2 section 3: a predicted "did not fit" shows both figures.
func TestPredictedDidNotFitShowsFigures(t *testing.T) {
	d := bench.DepthResult{Depth: 32768, Status: "did_not_fit", Reason: "predicted not to fit", Predicted: true, NeedMiB: 7762, UsableMiB: 6144}
	if got, want := DidNotFit(d), "didn't fit (predicted: needs ~8.1 GB, ~6.4 GB usable)"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got, want := DidNotFit(bench.DepthResult{Status: "did_not_fit", Reason: "out of memory"}), "did not fit"; got != want {
		t.Errorf("attempted: got %q, want %q", got, want)
	}
	table := Table(hw.Machine{CPU: "Broadcom BCM2712", Board: "Raspberry Pi 5", RAMBytes: 8 << 30}, bench.Build{Version: "1.2.0", Number: 13368, Commit: "abc1234"},
		[]Row{{ModelID: "qwen3-4b", Backend: "CPU", Results: []bench.DepthResult{d}}})
	if !strings.Contains(table, "didn't fit (predicted: needs ~8.1 GB, ~6.4 GB usable)") {
		t.Errorf("table:\n%s", table)
	}
}
