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
echo "start-up line of run $n" >&2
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

	s, err := Sustained(context.Background(), bin, "/q.gguf", 10*time.Minute, 0, nil)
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
		t.Fatalf("duration %v, observed %+v", s.DurationS, s.Observed)
	}
	// The sustained test runs without -v, so its log doesn't say how many
	// layers were offloaded or whether flash attention was on.
	if !s.Observed.LayersUnknown || !s.Observed.FlashAttentionUnknown {
		t.Errorf("observed %+v, want layers and flash attention unknown", s.Observed)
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
	if _, err := Sustained(context.Background(), bin, "/q.gguf", time.Minute, 0, nil); err == nil || !strings.Contains(err.Error(), "failed to load model") {
		t.Errorf("err = %v, want llama.cpp's error line", err)
	}

	slow := fakeBench(t, fakeHelp+`exec sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(200*time.Millisecond, cancel)
	start := time.Now()
	_, err := Sustained(ctx, slow, "/q.gguf", 10*time.Minute, 0, nil)
	if !errors.Is(err, context.Canceled) || time.Since(start) > 3*time.Second {
		t.Errorf("err = %v after %s, want context.Canceled promptly", err, time.Since(start))
	}
}

// Spec v0.2 section 8: the sustained file's raw log keeps the first run's full
// output; later runs' output is left out and counted. On the M4 MacBook Air,
// ~40 Metal start-up lines repeated for 143 runs made a 558 KB file.
func TestSustainedKeepsOnlyTheFirstRunsLog(t *testing.T) {
	bin, _ := sustainedBench(t, []float64{36.5, 36.4, 36.3, 36.2, 36.1})
	fakeClock(t, 2*time.Minute+30*time.Second)
	s, err := Sustained(context.Background(), bin, "/q.gguf", 10*time.Minute, 13, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Samples) != 4 || s.RunsAfterFirstOmitted != 3 {
		t.Errorf("%d samples, %d runs omitted; want 4 and 3", len(s.Samples), s.RunsAfterFirstOmitted)
	}
	if !strings.Contains(s.RawLog, "start-up line of run 1\n") || strings.Contains(s.RawLog, "run 2") {
		t.Errorf("raw log should hold run 1's output only:\n%s", s.RawLog)
	}
	if !strings.HasPrefix(s.RawLog, "=== llama-bench -m /q.gguf -p 0 -n 128 -d 0 -r 1 -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 13 -o json (run back to back") {
		t.Errorf("raw log header = %q", strings.SplitN(s.RawLog, "\n", 2)[0])
	}
}

// A later run that fails keeps its output in the raw log: errors stay visible.
func TestSustainedKeepsAFailedLaterRunsLog(t *testing.T) {
	dir := t.TempDir()
	count := filepath.Join(dir, "n")
	bin := fakeBench(t, fakeHelp+`echo x >> "`+count+`"; n=$(wc -l < "`+count+`" | tr -d ' ')
echo "start-up line of run $n" >&2
if [ "$n" -ge 3 ]; then echo "error: GPU lost" >&2; exit 1; fi
echo '[{"n_prompt":0,"n_gen":128,"backends":"CUDA","n_batch":2048,"n_ubatch":512,"n_threads":13,"type_k":"f16","type_v":"f16","split_mode":"layer","samples_ts":[200]}]'
`)
	fakeClock(t, 10*time.Second)
	s, err := Sustained(context.Background(), bin, "/q.gguf", 10*time.Minute, 0, nil)
	if err == nil || !strings.Contains(err.Error(), "GPU lost") {
		t.Fatalf("err = %v, want llama.cpp's error", err)
	}
	if !strings.Contains(s.RawLog, "run 1\n") || strings.Contains(s.RawLog, "run 2") ||
		!strings.Contains(s.RawLog, "start-up line of run 3\nerror: GPU lost") || s.RunsAfterFirstOmitted != 1 {
		t.Errorf("raw log (%d omitted):\n%s", s.RunsAfterFirstOmitted, s.RawLog)
	}
}

// About once a minute the test reports its progress: the whole minutes
// passed and the median speed of the runs that ended in the last minute.
// Nothing is reported at the end (the summary line says it).
func TestSustainedProgressEveryMinute(t *testing.T) {
	var tps []float64
	for i := 1; i <= 60; i++ {
		tps = append(tps, 40-float64((i-1)/6)) // 40 t/s in minute 1, 31 in minute 10
	}
	bin, _ := sustainedBench(t, tps)
	fakeClock(t, 10*time.Second)
	var got []string
	progress := func(minutes int, tps float64) { got = append(got, fmt.Sprintf("%d:%g", minutes, tps)) }
	if _, err := Sustained(context.Background(), bin, "/q.gguf", 10*time.Minute, 0, progress); err != nil {
		t.Fatal(err)
	}
	want := "1:40,2:39,3:38,4:37,5:36,6:35,7:34,8:33,9:32"
	if strings.Join(got, ",") != want {
		t.Errorf("progress = %s, want %s", strings.Join(got, ","), want)
	}

	// A run longer than a minute reports once, at the latest whole minute.
	bin, _ = sustainedBench(t, []float64{30, 29, 28})
	fakeClock(t, 150*time.Second)
	got = nil
	if _, err := Sustained(context.Background(), bin, "/q.gguf", 5*time.Minute, 0, progress); err != nil {
		t.Fatal(err)
	}
	if want := "2:30"; strings.Join(got, ",") != want {
		t.Errorf("progress with 2.5-minute runs = %s, want %s", strings.Join(got, ","), want)
	}
}
