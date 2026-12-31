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

	"github.com/isometron/cli/internal/sensors"
)

func readFixture(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// fakeBench writes an executable shell script standing in for llama-bench.
func fakeBench(t *testing.T, script string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "llama-bench")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

const fakeHelp = `if [ "$1" = "--help" ]; then echo "  -d, --n-depth <n>   (default: 0)"; exit 0; fi
if [ "$1" = "--version" ]; then echo "version: 1.1.1-dev (build 13041, commit 56354d960)" >&2; exit 0; fi
`

func TestMain(m *testing.M) {
	// No test waits a real minute: tests that care about the pause set Sleep.
	Sleep = func(ctx context.Context, d time.Duration) error { return ctx.Err() }
	os.Exit(m.Run())
}

// Spec v0.2 section 4: of 7 repeats, the first 2 are warm-up: kept, but left
// out of the median and standard deviation (the Mac's 32K PP ramp).
func TestStatsDiscardFirstTwo(t *testing.T) {
	samples := []float64{44.9, 60.6, 70.0, 70.0, 70.6, 70.3, 70.5}
	m := NewMetric(samples)
	if m.MedianTPS != 70.3 {
		t.Errorf("median = %v, want 70.3 (repeats 3-7)", m.MedianTPS)
	}
	if want := SampleStddev(samples[2:]); m.StddevTPS != want || m.StddevTPS > 0.5 {
		t.Errorf("stddev = %v, want %v (repeats 3-7)", m.StddevTPS, want)
	}
	if len(m.SamplesTPS) != 7 || m.SamplesTPS[0] != 44.9 {
		t.Errorf("samples = %v, want all 7 kept in order", m.SamplesTPS)
	}
}

// A 60-second pause comes before each depth that runs; depths skipped
// without running get none.
func TestCooldownBeforeEachDepth(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/ok.json"`)
	var events []string
	old := Sleep
	Sleep = func(ctx context.Context, d time.Duration) error {
		events = append(events, fmt.Sprintf("sleep %s", d))
		return nil
	}
	t.Cleanup(func() { Sleep = old })
	opt := Options{
		Progress: func(depth int, done *DepthResult) {
			if done == nil {
				events = append(events, fmt.Sprintf("%d start", depth))
			} else {
				events = append(events, fmt.Sprintf("%d %s", depth, done.Status))
			}
		},
		Cooling: func(depth int, d time.Duration) { events = append(events, fmt.Sprintf("%d cooling %s", depth, d)) },
	}
	if _, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, opt); err != nil {
		t.Fatal(err)
	}
	want := "0 cooling 1m0s,sleep 1m0s,0 start,0 ok," +
		"8192 cooling 1m0s,sleep 1m0s,8192 start,8192 ok," +
		"32768 cooling 1m0s,sleep 1m0s,32768 start,32768 ok"
	if got := strings.Join(events, ","); got != want {
		t.Errorf("events = %s\nwant     %s", got, want)
	}

	events = nil
	RunModel(context.Background(), bin, "/m.gguf", 8192, opt)
	want = "0 cooling 1m0s,sleep 1m0s,0 start,0 ok,8192 did_not_fit,32768 did_not_fit"
	if got := strings.Join(events, ","); got != want {
		t.Errorf("with max context 8192: events = %s\nwant %s", got, want)
	}
}

// Review focus 1: Ctrl-C during the pause stops at once, before llama-bench
// starts, and RunModel says it was cancelled (so no result file is written).
func TestInterruptDuringCooldownStops(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "calls")
	bin := fakeBench(t, fakeHelp+`echo run >> "`+marker+`"`)
	old := Sleep
	Sleep = sleepContext // the real pause, cut short by the context
	t.Cleanup(func() { Sleep = old })
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	start := time.Now()
	results, _, _, err := RunModel(ctx, bin, "/m.gguf", 262144, Options{})
	if took := time.Since(start); took > 5*time.Second {
		t.Errorf("RunModel took %s after Ctrl-C during the 60 s pause, want prompt", took)
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
	if len(results) != 0 {
		t.Errorf("results = %+v, want none", results)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Error("llama-bench started after Ctrl-C during the pause")
	}
}

func TestMedianAndStddev(t *testing.T) {
	xs := []float64{6863.1, 7147.55, 7136.37, 7115.79, 7237.21}
	if got := Median(xs); got != 7136.37 {
		t.Errorf("Median = %v, want 7136.37", got)
	}
	if got := SampleStddev(xs); math.Abs(got-140.340031) > 0.001 {
		t.Errorf("SampleStddev = %v, want 140.340031", got)
	}
	if xs[0] != 6863.1 {
		t.Error("Median must not reorder its input")
	}
}

func TestParseBenchJSON(t *testing.T) {
	pp, tg, s, err := ParseBenchJSON([]byte(readFixture(t, "ok.json")))
	if err != nil {
		t.Fatal(err)
	}
	if len(pp.SamplesTPS) != 7 || len(tg.SamplesTPS) != 7 {
		t.Fatalf("want 7 samples each, got %d and %d", len(pp.SamplesTPS), len(tg.SamplesTPS))
	}
	if pp.MedianTPS < 300 || pp.MedianTPS > 330 {
		t.Errorf("PP median = %v, want ~312", pp.MedianTPS)
	}
	if tg.MedianTPS < 34 || tg.MedianTPS > 38 {
		t.Errorf("TG median = %v, want ~35.8", tg.MedianTPS)
	}
	if s.Backend != "Metal" || s.TypeK != "f16" || s.TypeV != "f16" || s.Batch != 2048 || s.UBatch != 512 || s.Threads != 4 || s.SplitMode != "layer" {
		t.Errorf("settings = %+v", s)
	}
}

func TestParseBenchJSONRejectsEmpty(t *testing.T) {
	if _, _, _, err := ParseBenchJSON([]byte("[]")); err == nil {
		t.Error("want an error when PP and TG entries are missing")
	}
}

func TestNormalizeBackend(t *testing.T) {
	for in, want := range map[string]string{"MTL,BLAS": "Metal", "CUDA": "CUDA", "ROCm": "ROCm", "Vulkan": "Vulkan", "BLAS": "CPU", "CPU": "CPU", "": "CPU"} {
		if got := normalizeBackend(in); got != want {
			t.Errorf("normalizeBackend(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestParseLog(t *testing.T) {
	o := ParseLog(readFixture(t, "ok.log"))
	if o.LayersOffloaded != 37 || o.LayersTotal != 37 {
		t.Errorf("offloaded %d/%d, want 37/37", o.LayersOffloaded, o.LayersTotal)
	}
	if !o.FlashAttention {
		t.Error("flash attention should be enabled")
	}
	if ParseLog("llama_context: flash_attn            = disabled").FlashAttention {
		t.Error("flash attention should be disabled")
	}
}

func TestIsOutOfMemory(t *testing.T) {
	if !IsOutOfMemory(readFixture(t, "oom.log")) {
		t.Error("Metal OOM log not detected")
	}
	if IsOutOfMemory(readFixture(t, "ok.log")) {
		t.Error("normal log detected as OOM")
	}
	for _, s := range []string{"CUDA error: out of memory", "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: out of memory", "failed to allocate buffer for kv cache", "ErrorOutOfDeviceMemory"} {
		if !IsOutOfMemory(s) {
			t.Errorf("%q not detected as OOM", s)
		}
	}
}

// A harmless allocation warning early in the log (llama.cpp falls back and
// carries on) must not turn a later, unrelated crash into "did not fit".
func TestOutOfMemoryOnlyCountsTheEndOfTheLog(t *testing.T) {
	early := "ggml_backend: failed to allocate pinned buffer, falling back to pageable memory\n"
	filler := strings.Repeat("llama_model_loader: some line\n", 60)
	crash := "CUDA error: an illegal memory access was encountered\n"
	if IsOutOfMemory(early + filler + crash) {
		t.Error("an early, harmless allocation warning made a crash look like out of memory")
	}
	if !IsOutOfMemory(filler + "ggml_metal: out of memory\n" + strings.Repeat("teardown\n", 20)) {
		t.Error("an out-of-memory message near the end must still count")
	}
}

func TestProbe(t *testing.T) {
	b, err := Probe(fakeBench(t, fakeHelp))
	if err != nil {
		t.Fatal(err)
	}
	if b.Version != "1.1.1-dev" || b.Number != 13041 || b.Commit != "56354d960" {
		t.Errorf("Probe = %+v", b)
	}
}

func TestRejectsBenchWithoutDepthFlag(t *testing.T) {
	old := fakeBench(t, `if [ "$1" = "--help" ]; then echo "  -p, --n-prompt <n>"; exit 0; fi
echo "version: 0.0.1 (build 4000, commit abcdef1)"`)
	_, err := Probe(old)
	if err == nil || !strings.Contains(err.Error(), "too old") {
		t.Errorf("err = %v, want a 'too old' error", err)
	}
}

// A llama-bench that can't start (missing library, blocked by macOS) is not
// "too old": say it failed to start and show why.
func TestProbeReportsBenchThatWontStart(t *testing.T) {
	broken := fakeBench(t, `echo "llama-bench: error while loading shared libraries: libllama.so.1: cannot open shared object file: No such file or directory" >&2; exit 127`)
	_, err := Probe(broken)
	if err == nil {
		t.Fatal("want an error")
	}
	msg := err.Error()
	if strings.Contains(msg, "too old") || !strings.Contains(msg, "failed to start") || !strings.Contains(msg, "libllama.so.1: cannot open shared object file") {
		t.Errorf("err = %q, want 'failed to start' with the loader's message, not 'too old'", msg)
	}
}

func TestFindLlamaBenchMissing(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	_, err := Find("")
	if err == nil || !strings.Contains(err.Error(), PinnedBuild) {
		t.Errorf("err = %v, want it to name the pinned build %s", err, PinnedBuild)
	}
	if _, err := Find(filepath.Join(t.TempDir(), "nope")); err == nil {
		t.Error("want an error for a missing --llama-bench path")
	}
}

// Spec v0.2 section 6 pins llama.cpp v1.2.0 (build b13368), and the message
// for a missing llama-bench names it.
func TestPinnedBuildIsV120(t *testing.T) {
	if PinnedBuild != "b13368" || PinnedVersion != "1.2.0" {
		t.Errorf("pinned = %s / %s, want b13368 / 1.2.0", PinnedBuild, PinnedVersion)
	}
	t.Setenv("PATH", t.TempDir())
	_, err := Find("")
	if err == nil || !strings.Contains(err.Error(), "llama.cpp v1.2.0 (build b13368)") || !strings.Contains(err.Error(), "releases/tag/b13368") {
		t.Errorf("err = %v, want it to name llama.cpp v1.2.0 (build b13368) and its release page", err)
	}
}

func TestPinnedBuildMatchesScript(t *testing.T) {
	b, err := os.ReadFile("../../scripts/llama-cpp-version")
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.TrimSpace(string(b)); got != PinnedBuild {
		t.Errorf("scripts/llama-cpp-version = %q, PinnedBuild = %q", got, PinnedBuild)
	}
}

func TestRunModelOK(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/ok.json"; cat "`+dir+`/ok.log" >&2`)
	results, obs, raw, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 3 {
		t.Fatalf("got %d depth results, want 3", len(results))
	}
	for i, d := range []int{0, 8192, 32768} {
		if results[i].Depth != d || results[i].Status != "ok" || results[i].PP == nil || results[i].TG == nil {
			t.Errorf("result %d = %+v", i, results[i])
		}
	}
	if obs == nil || obs.LayersOffloaded != 37 || !obs.FlashAttention || obs.Backend != "Metal" {
		t.Errorf("observed = %+v", obs)
	}
	if !strings.Contains(raw, "offloaded 37/37 layers") || !strings.Contains(raw, "-d 32768") {
		t.Error("raw log should contain each depth's command and output")
	}
}

func TestMaxContextPrecheck(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "called")
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`echo "$@" >> "`+marker+`"; cat "`+dir+`/ok.json"`)
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 8192, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if results[0].Status != "ok" {
		t.Errorf("depth 0 = %+v, want ok", results[0])
	}
	for _, r := range results[1:] {
		if r.Status != "did_not_fit" || r.Reason != "exceeds model max context" {
			t.Errorf("depth %d = %+v, want did_not_fit (exceeds model max context)", r.Depth, r)
		}
	}
	calls, _ := os.ReadFile(marker)
	if n := strings.Count(string(calls), "\n"); n != 1 {
		t.Errorf("llama-bench called %d times, want 1 (depths beyond max context are skipped)", n)
	}
}

func TestRunModelOutOfMemoryIsDidNotFit(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/oom.log" >&2; exit 1`)
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range results {
		if r.Status != "did_not_fit" || r.Reason != "out of memory" {
			t.Errorf("depth %d = %+v, want did_not_fit (out of memory)", r.Depth, r)
		}
	}
}

func TestNonOOMFailureIsError(t *testing.T) {
	bin := fakeBench(t, fakeHelp+`echo "error: failed to load model" >&2; exit 3`)
	results, obs, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if obs != nil {
		t.Error("no depth ran, so observed settings should be nil")
	}
	for _, r := range results {
		if want := "llama-bench exited with status 3: error: failed to load model"; r.Status != "error" || r.Reason != want {
			t.Errorf("depth %d = %+v, want error %q", r.Depth, r, want)
		}
	}
}

// A crash (here SIGABRT, as ggml_abort does after a CUDA error) names the
// signal and llama.cpp's error line instead of Go's "exit status -1".
func TestCrashNamesSignalAndErrorLine(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/cuda-illegal-access.log" >&2; kill -ABRT $$`)
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{})
	if err != nil {
		t.Fatal(err)
	}
	// The signal's name comes from the OS ("aborted" on Linux, "abort trap" on macOS).
	prefix, suffix := "llama-bench crashed (signal: ", "): CUDA error: an illegal memory access was encountered"
	for _, r := range results {
		if r.Status != "error" || !strings.HasPrefix(r.Reason, prefix) || !strings.HasSuffix(r.Reason, suffix) {
			t.Errorf("depth %d = %+v, want error %q<signal>%q", r.Depth, r, prefix, suffix)
		}
	}
}

func TestErrorLine(t *testing.T) {
	crash, err := os.ReadFile("testdata/cuda-illegal-access.log")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct{ name, log, want string }{
		{"CUDA error beats later lines", string(crash), "CUDA error: an illegal memory access was encountered"},
		{"backend error beats an earlier generic failure", "ggml_cuda_compute_forward: CONCAT failed\nCUDA error: an illegal memory access was encountered\n", "CUDA error: an illegal memory access was encountered"},
		{"GGML_ASSERT", "load ok\n/src/ggml.c:123: GGML_ASSERT(n > 0) failed\n", "/src/ggml.c:123: GGML_ASSERT(n > 0) failed"},
		{"error prefix", "llama_model_load: error loading model: bad magic\nerror: failed to load model\n", "llama_model_load: error loading model: bad magic"},
		{"nothing recognisable", "some output\nmore output\n", ""},
		{"long line is cut", "error: " + strings.Repeat("x", 300), "error: " + strings.Repeat("x", 193) + "…"},
	}
	for _, c := range cases {
		if got := ErrorLine(c.log); got != c.want {
			t.Errorf("%s: ErrorLine = %q, want %q", c.name, got, c.want)
		}
	}
}

func TestRunModelReportsProgress(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/ok.json"`)
	var events []string
	progress := func(depth int, done *DepthResult) {
		if done == nil {
			events = append(events, fmt.Sprintf("%d start", depth))
		} else {
			events = append(events, fmt.Sprintf("%d %s", depth, done.Status))
		}
	}
	if _, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{Progress: progress}); err != nil {
		t.Fatal(err)
	}
	want := "0 start,0 ok,8192 start,8192 ok,32768 start,32768 ok"
	if got := strings.Join(events, ","); got != want {
		t.Errorf("events = %s, want %s", got, want)
	}

	events = nil
	RunModel(context.Background(), bin, "/m.gguf", 8192, Options{Progress: progress})
	want = "0 start,0 ok,8192 did_not_fit,32768 did_not_fit"
	if got := strings.Join(events, ","); got != want {
		t.Errorf("with max context 8192: events = %s, want %s (skipped depths report only their result)", got, want)
	}
}

// Linux's OOM killer (and macOS under memory pressure) ends llama-bench with
// SIGKILL and no message; that depth did not fit (seen at 32K on an 8 GB Pi 5).
func TestKilledBySystemIsDidNotFit(t *testing.T) {
	bin := fakeBench(t, fakeHelp+`kill -KILL $$`)
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range results {
		if r.Status != "did_not_fit" || r.Reason != "out of memory (killed by the system)" {
			t.Errorf("depth %d = %+v, want did_not_fit (out of memory (killed by the system))", r.Depth, r)
		}
	}
}

// Ctrl-C cancels the context, which also SIGKILLs llama-bench: that is not
// running out of memory.
func TestCancelledRunIsNotDidNotFit(t *testing.T) {
	bin := fakeBench(t, fakeHelp+`exec sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(300*time.Millisecond, cancel)
	results, _, _, _ := RunModel(ctx, bin, "/m.gguf", 262144, Options{})
	for _, r := range results {
		if r.Status == "did_not_fit" {
			t.Errorf("depth %d = %+v: a cancelled run must not be recorded as did_not_fit", r.Depth, r)
		}
	}
}

// Once the run is cancelled, no further depth starts and RunModel says so.
func TestCancelStopsLaterDepths(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "calls")
	bin := fakeBench(t, fakeHelp+`echo run >> "`+marker+`"; exec sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(300*time.Millisecond, cancel)
	_, _, _, err := RunModel(ctx, bin, "/m.gguf", 262144, Options{})
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
	calls, _ := os.ReadFile(marker)
	if n := strings.Count(string(calls), "\n"); n != 1 {
		t.Errorf("llama-bench started %d times, want 1 (no depth after cancel)", n)
	}
}

// A CUDA out-of-memory abort followed by a long debugger backtrace is still
// "did not fit": CUDA's own fatal allocation messages count anywhere in the log
// (CLI #10). Generic allocation warnings still only count near the end.
func TestCudaOOMWithLongBacktraceIsDidNotFit(t *testing.T) {
	var bt strings.Builder
	for i := 0; i < 80; i++ {
		fmt.Fprintf(&bt, "#%d  0x00007f%08x in ggml_abort () from /opt/llama/libggml-base.so\n", i, i)
	}
	for _, msg := range []string{
		"CUDA error: out of memory\n  current device: 0, in function ggml_cuda_pool_malloc at ggml-cuda.cu:512\n",
		"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: out of memory\n",
	} {
		if !IsOutOfMemory("llama_model_loader: loaded\n" + msg + bt.String()) {
			t.Errorf("%q followed by a long backtrace not detected as OOM", strings.SplitN(msg, "\n", 2)[0])
		}
	}
	early := "ggml_backend: failed to allocate pinned buffer, falling back to pageable memory\n"
	if IsOutOfMemory(early + bt.String() + "CUDA error: an illegal memory access was encountered\n") {
		t.Error("a generic early warning still turns a crash into out of memory")
	}
}

// Sensors are read just before and just after each depth runs, and stored
// with that depth; a depth that never ran has none.
func TestRunModelReadsSensorsAroundEachDepth(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/ok.json"`)
	n := 0
	read := func(context.Context) []sensors.Reading {
		n++
		return []sensors.Reading{{Name: "power", Value: float64(n), Unit: "W", Scope: sensors.ScopeWholeComputer}}
	}
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 8192, Options{Sensors: read})
	if err != nil {
		t.Fatal(err)
	}
	if b, a := results[0].SensorsBefore, results[0].SensorsAfter; len(b) != 1 || b[0].Value != 1 || len(a) != 1 || a[0].Value != 2 {
		t.Errorf("depth 0 sensors before %+v after %+v, want readings 1 and 2", b, a)
	}
	if results[1].SensorsBefore != nil || results[1].SensorsAfter != nil {
		t.Errorf("a depth that never ran has sensors: %+v", results[1])
	}
}

// Review focus 3: a depth predicted not to fit is never attempted (no
// pause, no llama-bench) and says "predicted" with both figures.
func TestPredictedDidNotFitSkipsDepth(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "calls")
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`echo "$@" >> "`+marker+`"; cat "`+dir+`/ok.json"`)
	pauses := 0
	opt := Options{
		Cooling: func(int, time.Duration) { pauses++ },
		Fits: func(depth int) (bool, int64, int64) {
			return depth < 32768, 7762, 6144
		},
	}
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, opt)
	if err != nil {
		t.Fatal(err)
	}
	r := results[2]
	if r.Status != "did_not_fit" || !r.Predicted || r.NeedMiB != 7762 || r.UsableMiB != 6144 || r.Reason != "predicted not to fit" {
		t.Errorf("32K = %+v, want predicted did_not_fit with 7762 / 6144 MiB", r)
	}
	if results[0].Predicted || results[1].Predicted || results[1].Status != "ok" {
		t.Errorf("0/8K = %+v / %+v", results[0], results[1])
	}
	calls, _ := os.ReadFile(marker)
	if strings.Contains(string(calls), "-d 32768") || pauses != 2 {
		t.Errorf("32K was attempted (%d pauses):\n%s", pauses, calls)
	}
}

// A depth that was attempted and ran out of memory stays plain "did not
// fit", without the prediction's figures.
func TestAttemptedDidNotFitStaysUnpredicted(t *testing.T) {
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`cat "`+dir+`/oom.log" >&2; exit 1`)
	results, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{Fits: func(int) (bool, int64, int64) { return true, 3399, 6144 }})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range results {
		if r.Status != "did_not_fit" || r.Predicted || r.NeedMiB != 0 || r.UsableMiB != 0 {
			t.Errorf("depth %d = %+v, want an unpredicted did_not_fit", r.Depth, r)
		}
	}
}

// A flash-attention value the CLI doesn't recognise is "not recorded", never
// "off" (spec v0.2 review): a newer build might print "auto".
func TestFlashAttnUnknownValueIsNotRecorded(t *testing.T) {
	for in, want := range map[string]*bool{
		"llama_context: flash_attn = enabled\n":  ptr(true),
		"llama_context: flash_attn = on\n":       ptr(true),
		"llama_context: flash_attn = 1\n":        ptr(true),
		"llama_context: flash_attn = disabled\n": ptr(false),
		"llama_context: flash_attn = off\n":      ptr(false),
		"llama_context: flash_attn = 0\n":        ptr(false),
		"llama_context: flash_attn = auto\n":     nil,
		"llama_context: flash_attn = auto\nllama_context: Flash Attention was auto, set to enabled\n": ptr(true),
	} {
		o := ParseLog(in)
		switch {
		case want == nil && !o.FlashAttentionUnknown:
			t.Errorf("%q: recorded %v, want not recorded", in, o.FlashAttention)
		case want != nil && (o.FlashAttentionUnknown || o.FlashAttention != *want):
			t.Errorf("%q: got %v (unknown %v), want %v", in, o.FlashAttention, o.FlashAttentionUnknown, *want)
		}
	}
}

func ptr(b bool) *bool { return &b }

// A depth whose JSON doesn't carry exactly the spec's repetitions is an
// error, never "ok" with a median of 0 (spec v0.2 review).
func TestWrongSampleCountIsError(t *testing.T) {
	entry := func(np, ng int, n int) string {
		s := make([]string, n)
		for i := range s {
			s[i] = "30.5"
		}
		return fmt.Sprintf(`{"n_prompt":%d,"n_gen":%d,"backends":"Metal","type_k":"f16","type_v":"f16","samples_ts":[%s]}`, np, ng, strings.Join(s, ","))
	}
	for _, n := range []int{0, 5, 8} {
		js := "[" + entry(512, 0, 7) + "," + entry(0, 128, n) + "]"
		if _, _, _, err := ParseBenchJSON([]byte(js)); err == nil {
			t.Errorf("%d samples: no error", n)
		}
	}
	js := "[" + entry(512, 0, 7) + "," + entry(0, 128, 7) + "]"
	if _, _, _, err := ParseBenchJSON([]byte(js)); err != nil {
		t.Errorf("7 samples: %v", err)
	}
}

// Spec v0.2 section 6: when the process may use fewer CPUs than the machine
// has, every depth's command carries -t with that number.
func TestRunModelPassesThreadCap(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "calls")
	dir, _ := filepath.Abs("testdata")
	bin := fakeBench(t, fakeHelp+`echo "$@" >> "`+marker+`"; cat "`+dir+`/ok.json"`)
	if _, _, _, err := RunModel(context.Background(), bin, "/m.gguf", 262144, Options{Threads: 13}); err != nil {
		t.Fatal(err)
	}
	calls, _ := os.ReadFile(marker)
	if n := strings.Count(string(calls), "-ub 512 -t 13 -o json"); n != 3 {
		t.Errorf("-t 13 in %d of 3 commands:\n%s", n, calls)
	}
}

// Ctrl-C while llama-bench runs kills it; the depth gets no result (no
// "llama-bench crashed (signal: killed)" line before "interrupted"), and
// RunModel returns the context's error.
func TestInterruptDuringDepthReportsNoResult(t *testing.T) {
	bin := fakeBench(t, fakeHelp+`exec sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	var done []DepthResult
	opt := Options{Progress: func(depth int, d *DepthResult) {
		if d == nil {
			time.AfterFunc(200*time.Millisecond, cancel)
			return
		}
		done = append(done, *d)
	}}
	start := time.Now()
	results, _, _, err := RunModel(ctx, bin, "/m.gguf", 262144, opt)
	if !errors.Is(err, context.Canceled) || time.Since(start) > 4*time.Second {
		t.Errorf("err = %v after %s, want context.Canceled promptly", err, time.Since(start))
	}
	if len(done) != 0 || len(results) != 0 {
		t.Errorf("reported %+v (results %+v), want nothing for the interrupted depth", done, results)
	}
}
