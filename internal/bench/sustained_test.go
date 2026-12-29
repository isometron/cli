package bench

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// sustainedBench is a llama-bench stand-in for the sustained test: run N
// prints the Nth value of tps as its TG result, and appends its arguments to
// the returned calls file.
func sustainedBench(t *testing.T, tps []float64) (bin, calls string) {
	t.Helper()
	dir := t.TempDir()
	var vals strings.Builder
	for _, v := range tps {
		fmt.Fprintln(&vals, v)
	}
	if err := os.WriteFile(filepath.Join(dir, "values"), []byte(vals.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	calls = filepath.Join(dir, "calls")
	bin = fakeBench(t, fakeHelp+`echo "$@" >> "`+calls+`"
n=$(wc -l < "`+calls+`" | tr -d ' ')
v=$(sed -n "${n}p" "`+dir+`/values")
echo '[{"n_prompt":0,"n_gen":128,"backends":"MTL,BLAS","n_batch":2048,"n_ubatch":512,"n_threads":4,"type_k":"f16","type_v":"f16","split_mode":"layer","samples_ts":['$v']}]'
`)
	return bin, calls
}

// fakeClock returns a Now that starts at a fixed time and moves step forward
// on every call after the first.
func fakeClock(t *testing.T, step time.Duration) {
	t.Helper()
	base := time.Date(2026, 12, 28, 14, 0, 0, 0, time.UTC)
	calls := 0
	old := Now
	Now = func() time.Time {
		at := base.Add(time.Duration(calls) * step)
		calls++
		return at
	}
	t.Cleanup(func() { Now = old })
}

// Spec v0.2 section 5: sustained TG is the median of the last minute, and the
// drop is measured against the median of the first minute. The Mac held
// 36.5 t/s at first and fell about 16% by minute 10.
func TestSustainedMediansAndDrop(t *testing.T) {
	// 60 runs, each ending 10 s after the last: minute 1 is runs 1-6, the
	// last minute (after 9:00) runs 55-60.
	var tps []float64
	for i := 1; i <= 60; i++ {
		switch {
		case i <= 6:
			tps = append(tps, []float64{36.4, 36.5, 36.6, 36.5, 36.5, 36.4}[i-1])
		case i >= 55:
			tps = append(tps, []float64{30.6, 30.7, 30.8, 30.7, 30.6, 30.7}[i-55])
		default:
			tps = append(tps, 36.5-float64(i-6)*0.12)
		}
	}
	bin, calls := sustainedBench(t, tps)
	fakeClock(t, 10*time.Second)

	s, err := Sustained(context.Background(), bin, "/q.gguf", 10*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Samples) != 60 {
		t.Fatalf("%d samples, want 60 (runs back to back until 10 minutes have passed)", len(s.Samples))
	}
	if s.Samples[0].OffsetS != 10 || s.Samples[0].TPS != 36.4 || s.Samples[59].OffsetS != 600 || s.Samples[59].TPS != 30.7 {
		t.Errorf("first/last samples = %+v / %+v", s.Samples[0], s.Samples[59])
	}
	if s.SustainedTPS != 30.7 || s.FirstMinuteTPS != 36.5 {
		t.Errorf("sustained %v, first minute %v; want 30.7 and 36.5", s.SustainedTPS, s.FirstMinuteTPS)
	}
	if want := (36.5 - 30.7) / 36.5 * 100; math.Abs(s.DropPct-want) > 1e-9 {
		t.Errorf("drop = %v%%, want %v%%", s.DropPct, want)
	}
	if s.DurationS != 600 || s.Observed == nil || s.Observed.Backend != "Metal" {
		t.Errorf("duration %v, observed %+v", s.DurationS, s.Observed)
	}
	b, _ := os.ReadFile(calls)
	first := strings.SplitN(string(b), "\n", 2)[0]
	if first != "-m /q.gguf -p 0 -n 128 -d 0 -r 1 -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -o json" {
		t.Errorf("llama-bench args = %q", first)
	}
}

// A failed run ends the sustained test with an error; Ctrl-C ends it with the
// context's error and no result.
func TestSustainedStopsOnFailureAndInterrupt(t *testing.T) {
	bin := fakeBench(t, fakeHelp+`echo "error: failed to load model" >&2; exit 3`)
	if _, err := Sustained(context.Background(), bin, "/q.gguf", time.Minute); err == nil || !strings.Contains(err.Error(), "failed to load model") {
		t.Errorf("err = %v, want llama.cpp's error line", err)
	}

	slow := fakeBench(t, fakeHelp+`exec sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(200*time.Millisecond, cancel)
	start := time.Now()
	_, err := Sustained(ctx, slow, "/q.gguf", 10*time.Minute)
	if !errors.Is(err, context.Canceled) || time.Since(start) > 3*time.Second {
		t.Errorf("err = %v after %s, want context.Canceled promptly", err, time.Since(start))
	}
}
