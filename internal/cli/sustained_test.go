package cli

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
)

// fakeModel makes run use a file named after each model, in a temp folder,
// as its verified copy, without hashing or downloading. It returns the IDs of
// the models run asked for, in order.
func fakeModel(t *testing.T) *[]string {
	t.Helper()
	dir := t.TempDir()
	var asked []string
	old := prepareModel
	prepareModel = func(_ context.Context, m spec.Model, _ string, _ io.Writer) (string, error) {
		asked = append(asked, m.ID)
		return filepath.Join(dir, m.GGUF.File), nil
	}
	t.Cleanup(func() { prepareModel = old })
	return &asked
}

// m4Machine makes run see an M4 MacBook Air with 16 GB, so which models fit
// doesn't depend on the machine running the tests.
func m4Machine(t *testing.T) {
	t.Helper()
	old := detectMachine
	detectMachine = func() (hw.Machine, error) {
		return hw.Machine{OSFamily: "darwin", OS: "macOS", OSVersion: "27.2.1", CPU: "Apple M4", AppleChip: "Apple M4", RAMBytes: 16 << 30}, nil
	}
	t.Cleanup(func() { detectMachine = old })
}

// benchScript writes a llama-bench stand-in reporting the pinned build that
// runs body for a benchmark.
func benchScript(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "llama-bench")
	script := `#!/bin/sh
if [ "$1" = "--help" ]; then echo "  -d, --n-depth <n>"; exit 0; fi
if [ "$1" = "--version" ]; then echo "version: 1.2.0 (build 13368, commit 0123abc)" >&2; exit 0; fi
` + body
	if err := os.WriteFile(p, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

// workingBench is a llama-bench stand-in that answers both the sustained test
// (-p 0) and a normal depth, logging each call's arguments to the returned file.
func workingBench(t *testing.T) (bin, calls string) {
	t.Helper()
	calls = filepath.Join(t.TempDir(), "calls")
	const settings = `"backends":"MTL,BLAS","n_batch":2048,"n_ubatch":512,"n_threads":4,"type_k":"f16","type_v":"f16","split_mode":"layer"`
	pp := `{"n_prompt":512,"n_gen":0,` + settings + `,"samples_ts":[300,310,316,317,316,318,317]}`
	tg := `{"n_prompt":0,"n_gen":128,` + settings + `,"samples_ts":[35,36,36.3,36.2,36.4,36.3,36.3]}`
	sus := `{"n_prompt":0,"n_gen":128,` + settings + `,"samples_ts":[36.5]}`
	bin = benchScript(t, `echo "$@" >> "`+calls+`"
case " $* " in
*" -p 0 "*) echo '[`+sus+`]' ;;
*) echo '[`+pp+`,`+tg+`]'; echo "load_tensors: offloaded 37/37 layers to GPU" >&2; echo "llama_context: flash_attn = enabled" >&2 ;;
esac
`)
	return bin, calls
}

func callLines(t *testing.T, calls string) []string {
	t.Helper()
	b, _ := os.ReadFile(calls)
	return strings.Split(strings.TrimSpace(string(b)), "\n")
}

// Spec v0.2 section 4: the sustained test runs first, after the pause, and
// is saved as its own result file.
func TestSustainedRunsFirst(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	bin, calls := workingBench(t)
	out := filepath.Join(t.TempDir(), "results")
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, all)
	}
	lines := callLines(t, calls)
	if len(lines) != 4 || !strings.Contains(lines[0], " -p 0 -n 128 -d 0 -r 1 ") || !strings.Contains(lines[1], " -p 512 ") {
		t.Errorf("llama-bench calls, want the sustained test first then 3 depths:\n%s", strings.Join(lines, "\n"))
	}
	cool := strings.Index(all, "Sustained test: cooling down (60 s)")
	started := strings.Index(all, "Sustained test: 10 minutes of writing with qwen3-4b")
	model := strings.Index(all, "qwen3-4b: cooling down (60 s) before depth 0")
	if cool < 0 || started < cool || model < started {
		t.Errorf("want the pause, then the sustained test, then the model:\n%s", all)
	}
	if !strings.Contains(all, "Sustained writing speed: 36.5 t/s after") {
		t.Errorf("no sustained line in the summary:\n%s", all)
	}
	if strings.Contains(all, "failed") {
		t.Errorf("a successful sustained test reads as failed:\n%s", all)
	}
	var names []string
	entries, _ := os.ReadDir(out)
	for _, e := range entries {
		names = append(names, e.Name())
	}
	hasSuffix := func(suffix string) bool {
		return slices.ContainsFunc(names, func(n string) bool { return strings.HasSuffix(n, suffix) })
	}
	if len(names) != 2 || !hasSuffix("_qwen3-4b.json") || !hasSuffix("_sustained.json") {
		t.Errorf("result files = %v, want a qwen3-4b file and a sustained file", names)
	}
}

// Review focus 4: --models without qwen3-4b still runs the sustained test,
// getting qwen3-4b (downloading it if needed) first.
func TestSustainedNeedsQwen4BEvenWhenNotSelected(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	asked := fakeModel(t)
	bin, calls := workingBench(t)
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--yes", "--models", "qwen3.5-9b", "--out", filepath.Join(t.TempDir(), "r"), "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	if code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	if !slices.Equal(*asked, []string{"qwen3-4b", "qwen3.5-9b"}) {
		t.Errorf("models prepared = %v, want qwen3-4b (sustained) then qwen3.5-9b", *asked)
	}
	lines := callLines(t, calls)
	if !strings.Contains(lines[0], "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -p 0 ") {
		t.Errorf("sustained test didn't use qwen3-4b: %s", lines[0])
	}
}

func TestNoSustainedFlag(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	asked := fakeModel(t)
	bin, calls := workingBench(t)
	out := filepath.Join(t.TempDir(), "r")
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--yes", "--no-sustained", "--models", "qwen3.5-9b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	if code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	if !slices.Equal(*asked, []string{"qwen3.5-9b"}) {
		t.Errorf("models prepared = %v, want only qwen3.5-9b", *asked)
	}
	for _, l := range callLines(t, calls) {
		if strings.Contains(l, " -p 0 ") {
			t.Errorf("sustained test ran with --no-sustained: %s", l)
		}
	}
	if strings.Contains(stdout.String(), "Sustained test") || strings.Contains(stdout.String(), "Sustained writing") {
		t.Errorf("sustained output with --no-sustained:\n%s", stdout.String())
	}
	entries, _ := os.ReadDir(out)
	for _, e := range entries {
		if strings.Contains(e.Name(), "sustained") {
			t.Errorf("wrote %s with --no-sustained", e.Name())
		}
	}
}

// Review focus 2: a machine with no readable sensors runs normally and its
// files record null ("not available") for every reading, never zeros.
func TestRunWithoutSensorsRecordsNotAvailable(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	bin, _ := workingBench(t)
	out := filepath.Join(t.TempDir(), "r")
	var stdout, errb bytes.Buffer
	if code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb); code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	entries, _ := os.ReadDir(out)
	if len(entries) != 2 {
		t.Fatalf("files = %v", entries)
	}
	for _, e := range entries {
		b, _ := os.ReadFile(filepath.Join(out, e.Name()))
		if n := strings.Count(string(b), `"sensors_before": null`); n == 0 {
			t.Errorf("%s: no null sensors_before", e.Name())
		}
		if strings.Contains(string(b), `"sensors_before": [`) || strings.Contains(string(b), `"scope"`) {
			t.Errorf("%s: readings recorded with no sensors:\n%s", e.Name(), b)
		}
	}
}

// Spec v0.2 section 6: in a container whose CPU quota is smaller than the
// host (RunPod A100: 13.6 CPUs of 128), every llama-bench call is capped with
// -t, and the run says so; without a limit (the M4 Mac), no -t is passed.
func TestThreadCapPassedToEveryCall(t *testing.T) {
	noNetwork(t)
	fakeModel(t)
	old := detectMachine
	t.Cleanup(func() { detectMachine = old })
	for _, limit := range []int{13, 0} {
		detectMachine = func() (hw.Machine, error) {
			return hw.Machine{OSFamily: "darwin", OS: "macOS", OSVersion: "27.2.1", CPU: "Apple M4", AppleChip: "Apple M4", RAMBytes: 16 << 30, CPULimit: limit}, nil
		}
		bin, calls := workingBench(t)
		var stdout, errb bytes.Buffer
		code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", t.TempDir(), "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
		all := stdout.String() + errb.String()
		if code != 0 {
			t.Fatalf("limit %d: exit %d:\n%s", limit, code, all)
		}
		lines := callLines(t, calls)
		withT := 0
		for _, l := range lines {
			if strings.Contains(l, " -t 13 ") {
				withT++
			}
			if limit == 0 && strings.Contains(l, " -t ") {
				t.Errorf("no limit, but a call passed -t: %s", l)
			}
		}
		note := "Threads: 13 (the CPUs this process may use; llama.cpp's default would use more)"
		if limit == 13 && (withT != len(lines) || len(lines) != 4 || !strings.Contains(all, note)) {
			t.Errorf("limit 13: -t 13 in %d of %d calls; note shown: %v\n%s", withT, len(lines), strings.Contains(all, note), all)
		}
		if limit == 0 && strings.Contains(all, "Threads:") {
			t.Errorf("no limit, but a threads note:\n%s", all)
		}
	}
}

// The run prints a progress line about once a minute during the sustained
// test (here a 3-minute test whose runs end every 30 s), and says how long
// 32K may take when a model starts.
func TestSustainedProgressPrinted(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	bin, _ := workingBench(t)
	oldD, oldNow := bench.SustainedDuration, bench.Now
	t.Cleanup(func() { bench.SustainedDuration, bench.Now = oldD, oldNow })
	bench.SustainedDuration = 3 * time.Minute
	base, calls := time.Date(2026, 12, 30, 9, 0, 0, 0, time.UTC), 0
	bench.Now = func() time.Time {
		at := base.Add(time.Duration(calls) * 30 * time.Second)
		calls++
		return at
	}
	var stdout, errb bytes.Buffer
	if code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", t.TempDir(), "--no-update-check", "--llama-bench", bin}, &stdout, &errb); code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	out := stdout.String()
	for _, want := range []string{
		"Sustained test: 1 of 3 minutes, 36.5 t/s in the last minute\n",
		"Sustained test: 2 of 3 minutes, 36.5 t/s in the last minute\n",
		"qwen3-4b: benchmarking at depths 0, 8K, 32K. On laptops 32K takes the longest (20 minutes or more).",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "3 of 3 minutes") || strings.Contains(out, "\r") {
		t.Errorf("want no progress line at the end and no carriage returns:\n%s", out)
	}
}

// A "yes" to "likely won't fit. Continue?" means attempt it anyway: the
// per-depth prediction isn't applied to a model the user confirmed, so a real
// out-of-memory would be recorded as an attempted "did not fit". Here
// gpt-oss-20b (needs ~12.6 GB plus the 10% margin) on a 16 GB Mac (12.9 GB usable).
func TestConfirmedModelIsAttemptedAtEveryDepth(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	withProcesses(t, "", nil)
	interactive(t, "y\n")
	bin, calls := workingBench(t)
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--no-sustained", "--models", "gpt-oss-20b", "--out", filepath.Join(t.TempDir(), "r"), "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, all)
	}
	if !strings.Contains(all, "gpt-oss-20b likely won't fit (needs ~12.6 GB plus a 10% margin, you have 12.9 GB usable). Continue? [y/N]") {
		t.Errorf("no fit prompt:\n%s", all)
	}
	lines := callLines(t, calls)
	if len(lines) != 3 || !strings.Contains(lines[0], " -d 0 ") || !strings.Contains(lines[1], " -d 8192 ") || !strings.Contains(lines[2], " -d 32768 ") {
		t.Errorf("llama-bench calls, want all 3 depths:\n%s\noutput:\n%s", strings.Join(lines, "\n"), all)
	}
	if strings.Contains(all, "not attempted") {
		t.Errorf("a confirmed model was still skipped by the prediction:\n%s", all)
	}
}

// Spec v0.2 section 3: a depth predicted not to fit records the memory
// needed, the published figure (7,762 MiB for qwen3-4b at 32K), not the
// figure plus the 10% margin used in the comparison. A Raspberry Pi 5 8 GB
// (6,014 MiB usable) runs 0 and 8K and predicts 32K.
func TestPredictedNeedIsThePublishedFigure(t *testing.T) {
	noNetwork(t)
	fakeModel(t)
	old := detectMachine
	detectMachine = func() (hw.Machine, error) {
		return hw.Machine{OSFamily: "linux", OS: "Debian GNU/Linux", OSVersion: "12", CPU: "Cortex-A76", Board: "Raspberry Pi 5 Model B Rev 1.1", RAMBytes: 8255872 << 10}, nil
	}
	t.Cleanup(func() { detectMachine = old })
	bin, _ := workingBench(t)
	out := filepath.Join(t.TempDir(), "r")
	var stdout, errb bytes.Buffer
	if code := Main([]string{"run", "--yes", "--no-sustained", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb); code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	if want := "qwen3-4b  32K    didn't fit (predicted: needs ~8.1 GB, ~6.3 GB usable)"; !strings.Contains(stdout.String(), want) {
		t.Errorf("summary lacks %q:\n%s", want, stdout.String())
	}
	entries, _ := os.ReadDir(out)
	if len(entries) != 1 {
		t.Fatalf("result files = %v", entries)
	}
	b, _ := os.ReadFile(filepath.Join(out, entries[0].Name()))
	for _, want := range []string{`"need_mib": 7762`, `"usable_mib": 6014`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("result file lacks %s:\n%s", want, b)
		}
	}
}
