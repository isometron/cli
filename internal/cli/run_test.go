package cli

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"github.com/isometron/cli/internal/procs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/isometron/cli/internal/auth"
	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/version"
)

// fakeLlamaBench writes a llama-bench stand-in that reports the given build.
func fakeLlamaBench(t *testing.T, build int) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "llama-bench")
	script := fmt.Sprintf(`#!/bin/sh
if [ "$1" = "--help" ]; then echo "  -d, --n-depth <n>"; exit 0; fi
if [ "$1" = "--version" ]; then echo "version: 1.0.0 (build %d, commit b1b770d90)" >&2; exit 0; fi
exit 1
`, build)
	if err := os.WriteFile(p, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func noNetwork(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HTTPS_PROXY", "http://127.0.0.1:1") // any download attempt fails fast
}

// Non-interactive runs warn about a non-pinned build and carry on (here into a
// download, which the test's dead proxy makes fail).
func TestRunWarnsAndContinuesOnUnpinnedBuild(t *testing.T) {
	noNetwork(t)
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 12359)}, &out, &errb)
	all := out.String() + errb.String()
	for _, want := range []string{"WARNING: this is llama.cpp b12359; spec v0.2 flagship results use llama.cpp v1.2.0 (build b13368).", "releases/tag/b13368", "Continuing with llama.cpp b12359", "downloading"} {
		if !strings.Contains(all, want) {
			t.Errorf("output lacks %q:\n%s", want, all)
		}
	}
}

func TestRunAcceptsPinnedBuild(t *testing.T) {
	noNetwork(t)
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	if all := out.String() + errb.String(); strings.Contains(all, "WARNING") {
		t.Errorf("pinned build should not warn:\n%s", all)
	}
}

// fakeReleases serves a latest release v0.2.0 and counts requests.
func fakeReleases(t *testing.T) *atomic.Int32 {
	t.Helper()
	var calls atomic.Int32
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if strings.HasSuffix(r.URL.Path, "metadata.json") {
			fmt.Fprint(w, `{"cli_version":"0.2.0","spec_version":"0.3"}`)
			return
		}
		fmt.Fprintf(w, `{"tag_name":"v0.2.0","html_url":"https://github.com/isometron/cli/releases/tag/v0.2.0","assets":[{"name":"metadata.json","browser_download_url":"%s/metadata.json"}]}`, srv.URL)
	}))
	t.Cleanup(srv.Close)

	oldBase, oldVersion := updateAPIBase, version.Version
	updateAPIBase, version.Version = srv.URL, "0.1.0"
	t.Cleanup(func() { updateAPIBase, version.Version = oldBase, oldVersion })
	return &calls
}

func TestUpdateNotice(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	calls := fakeReleases(t)
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "nope"}, &out, &errb)
	if calls.Load() == 0 {
		t.Fatal("expected an update check")
	}
	for _, want := range []string{
		"This CLI is out of date: you have v0.1.0, and v0.2.0 is available.",
		"Download: https://github.com/isometron/cli/releases/tag/v0.2.0",
		"The new version uses spec v0.3. Results from v0.2 won't be compared with v0.3 results.",
		"Continuing (non-interactive).",
	} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout lacks %q:\n%s", want, out.String())
		}
	}
}

func TestUpdateCheckCanBeTurnedOff(t *testing.T) {
	for name, setup := range map[string]func(t *testing.T) []string{
		"flag": func(t *testing.T) []string { return []string{"--no-update-check"} },
		"env": func(t *testing.T) []string {
			t.Setenv("ISOMETRON_NO_UPDATE_CHECK", "1")
			return nil
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("XDG_CACHE_HOME", t.TempDir())
			calls := fakeReleases(t)
			args := append([]string{"run", "--models", "nope"}, setup(t)...)
			var out, errb bytes.Buffer
			Main(args, &out, &errb)
			if n := calls.Load(); n != 0 {
				t.Errorf("made %d update requests, want 0", n)
			}
		})
	}
}

func TestProgressLines(t *testing.T) {
	at := time.Date(2026, 12, 7, 14, 5, 0, 0, time.Local)
	if got, want := progressLine("qwen3-4b", 32768, nil, at, 0), "qwen3-4b: depth 32K started (14:05)"; got != want {
		t.Errorf("start = %q, want %q", got, want)
	}
	ok := &bench.DepthResult{Depth: 32768, Status: "ok", PP: &bench.Metric{MedianTPS: 210.2, StddevTPS: 2.1}, TG: &bench.Metric{MedianTPS: 28.44, StddevTPS: 0.12}}
	if got, want := progressLine("qwen3-4b", 32768, ok, at, 24*time.Minute+10*time.Second), "qwen3-4b: depth 32K done in 24m10s: PP 210 ± 2, TG 28.4 ± 0.1"; got != want {
		t.Errorf("done = %q, want %q", got, want)
	}
	dnf := &bench.DepthResult{Depth: 8192, Status: "did_not_fit", Reason: "out of memory"}
	if got, want := progressLine("qwen3-4b", 8192, dnf, at, 3*time.Second), "qwen3-4b: depth 8K did not fit (out of memory)"; got != want {
		t.Errorf("did not fit = %q, want %q", got, want)
	}
	predicted := &bench.DepthResult{Depth: 32768, Status: "did_not_fit", Reason: "predicted not to fit", Predicted: true, NeedMiB: 7762, UsableMiB: 6144}
	if got, want := progressLine("qwen3-4b", 32768, predicted, at, 0), "qwen3-4b: depth 32K didn't fit (predicted: needs ~8.1 GB, ~6.4 GB usable); not attempted"; got != want {
		t.Errorf("predicted = %q, want %q", got, want)
	}
	failed := &bench.DepthResult{Depth: 0, Status: "error", Reason: "llama-bench exited with status 3"}
	if got, want := progressLine("qwen3-4b", 0, failed, at, 3*time.Second), "qwen3-4b: depth 0 error: llama-bench exited with status 3"; got != want {
		t.Errorf("error = %q, want %q", got, want)
	}
}

// The time estimate matches v0.2's measured runs: 32K alone took 20 min on
// an M4 MacBook Air, while on fast GPUs it isn't the longest (an A100's depth
// 0, with the first load, took 1m14s and 32K 22s), so only laptops are named.
func TestBenchmarkingLine(t *testing.T) {
	want := "qwen3-4b: benchmarking at depths 0, 8K, 32K. On laptops 32K takes the longest (20 minutes or more)."
	if got := benchmarkingLine("qwen3-4b"); got != want {
		t.Errorf("got %q\nwant %q", got, want)
	}
}

// About once a minute during the 10-minute sustained test: a plain line (no
// carriage return), fine in scripts too.
func TestSustainedProgressLine(t *testing.T) {
	want := "Sustained test: 3 of 10 minutes, 31.6 t/s in the last minute"
	if got := sustainedProgressLine(3, 10*time.Minute, 31.62); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestCoolingLine(t *testing.T) {
	if got, want := coolingLine("qwen3-4b", 8192, 60*time.Second), "qwen3-4b: cooling down (60 s) before depth 8K"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestDiskSpaceWarning(t *testing.T) {
	w := diskSpaceWarning(50.2e9, 18.1e9, "/root/.cache/isometron/models")
	for _, want := range []string{"50.2 GB", "18.1 GB", "/root/.cache/isometron/models", "--models"} {
		if !strings.Contains(w, want) {
			t.Errorf("warning %q should mention %q", w, want)
		}
	}
	if w := diskSpaceWarning(5e9, 18e9, "/x"); w != "" {
		t.Errorf("enough space: want no warning, got %q", w)
	}
}

// Spec: "The CLI itself does not enforce the pin … it records the build so
// mismatches are visible." Scripts warn and continue; at a terminal, asking
// defaults to no.
func TestOtherBuildWarnsAndContinuesInScripts(t *testing.T) {
	other := bench.Build{Version: "1.1.1-dev", Number: 12000, Commit: "abc1234"}
	for _, o := range []runOptions{{yes: true}, {}} { // --yes, and non-interactive
		var out, errOut strings.Builder
		if !acceptBuild(o, other, &out, &errOut) {
			t.Errorf("yes=%v: acceptBuild = false, want true (warn and continue)", o.yes)
		}
		if !strings.Contains(out.String(), "WARNING: this is llama.cpp b12000") || !strings.Contains(out.String(), "Continuing with llama.cpp b12000") {
			t.Errorf("yes=%v: output = %q, want the warning and 'Continuing with llama.cpp b12000'", o.yes, out.String())
		}
	}

	isInteractive = func() bool { return true }
	defer func() { isInteractive = func() bool { return false } }()
	stdin = strings.NewReader("\n")
	var out, errOut strings.Builder
	if acceptBuild(runOptions{}, other, &out, &errOut) {
		t.Error("interactive, Enter: acceptBuild = true, want false (default no)")
	}
}

func TestRunNotesRepeatCPUFallback(t *testing.T) {
	got := runNotes("qwen3-4b", []string{"cpu_fallback"}, []string{"unstable"})
	want := []string{
		"qwen3-4b: did not run fully on the GPU (flagged cpu_fallback; it won't be compared)",
		"qwen3-4b: unstable (a metric varied by more than 10% across repeats 3-7; close other apps and run again)",
	}
	if !slices.Equal(got, want) {
		t.Errorf("runNotes = %q, want %q", got, want)
	}
	if got := runNotes("qwen3-4b", []string{}, []string{}); len(got) != 0 {
		t.Errorf("a clean run has notes: %q", got)
	}
}

func withProcesses(t *testing.T, ps string, err error) {
	t.Helper()
	old := listProcesses
	listProcesses = func() (string, error) { return ps, err }
	t.Cleanup(func() { listProcesses = old })
}

func TestRunWarnsAboutOtherServersAndContinuesInScripts(t *testing.T) {
	for _, extra := range [][]string{nil, {"--yes"}} {
		noNetwork(t)
		withProcesses(t, "/usr/local/bin/ollama serve", nil)
		var out, errb bytes.Buffer
		args := append([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, extra...)
		Main(args, &out, &errb)
		all := out.String() + errb.String()
		for _, want := range []string{"WARNING: another model server is running: Ollama", "Continuing with Ollama running.", "downloading"} {
			if !strings.Contains(all, want) {
				t.Errorf("%v: output lacks %q:\n%s", extra, want, all)
			}
		}
	}
}

func TestRunStopsAtOtherServerWhenUserSaysNo(t *testing.T) {
	noNetwork(t)
	withProcesses(t, "/usr/local/bin/llama-server -m x\n/Applications/LM Studio.app/Contents/MacOS/LM Studio", nil)
	isInteractive = func() bool { return true }
	defer func() { isInteractive = func() bool { return false } }()
	stdin = strings.NewReader("n\n")
	defer func() { stdin = strings.NewReader("") }()
	var out, errb bytes.Buffer
	code := Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if got := errb.String(); !strings.Contains(got, "Stopped. Quit LM Studio and llama-server and run again.") {
		t.Errorf("stderr = %q", got)
	}
	if strings.Contains(strings.ToLower(out.String()), "downloading") {
		t.Errorf("continued after no:\n%s", out.String())
	}
}

func TestProcessListFailureIsIgnored(t *testing.T) {
	noNetwork(t)
	withProcesses(t, "", errors.New("ps: not found"))
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	all := out.String() + errb.String()
	if strings.Contains(all, "another model server") || !strings.Contains(all, "downloading") {
		t.Errorf("a failed process list should be silent and the run should continue:\n%s", all)
	}
}

func TestOtherServerNote(t *testing.T) {
	if got, want := otherServerNote([]string{"LM Studio", "Ollama"}), "another model server was running (LM Studio and Ollama), so these results may be slower than this machine can do"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// ---------- v0.3: offering to submit at the end of a run ----------

func offerSetup(t *testing.T, signedIn bool, refuse string) (*[]http.Header, string, []string) {
	t.Helper()
	seen, addr := headerPlatform(t, refuse)
	if signedIn {
		if err := auth.Save(addr, auth.Credential{Token: "iso_saved", Login: "alice"}); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	return seen, addr, []string{resultFile(t, dir, "a.json"), resultFile(t, dir, "b.json")}
}

func interactive(t *testing.T, answer string) {
	t.Helper()
	isInteractive = func() bool { return true }
	stdin = strings.NewReader(answer)
	t.Cleanup(func() {
		isInteractive = func() bool { return false }
		stdin = strings.NewReader("")
	})
}

func TestOfferSubmitAsksAndSends(t *testing.T) {
	seen, addr, files := offerSetup(t, true, "")
	interactive(t, "y\n")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results"}, files, false, &out)
	if !strings.Contains(out.String(), "Submit 2 results to "+addr+" as alice? [y/N]") {
		t.Errorf("no prompt:\n%s", out.String())
	}
	if len(*seen) != 2 || !strings.Contains(out.String(), "a.json: published (run 7)") {
		t.Errorf("sent %d:\n%s", len(*seen), out.String())
	}
}

func TestOfferSubmitDefaultNo(t *testing.T) {
	seen, _, files := offerSetup(t, true, "")
	interactive(t, "\n")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results"}, files, false, &out)
	if len(*seen) != 0 {
		t.Errorf("sent %d without a yes", len(*seen))
	}
}

func TestOfferSubmitNeverAsksInScripts(t *testing.T) {
	seen, _, files := offerSetup(t, true, "")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results"}, files, false, &out) // non-interactive
	interactive(t, "y\n")
	offerSubmit(runOptions{out: "isometron-results", yes: true}, files, false, &out) // --yes
	if strings.Contains(out.String(), "[y/N]") || len(*seen) != 0 {
		t.Errorf("asked or sent in a script (%d sent):\n%s", len(*seen), out.String())
	}
}

func TestRunSubmitFlagSendsWithoutAsking(t *testing.T) {
	seen, _, files := offerSetup(t, true, "")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results", submit: true, yes: true}, files, false, &out)
	if len(*seen) != 2 || strings.Contains(out.String(), "[y/N]") {
		t.Errorf("sent %d:\n%s", len(*seen), out.String())
	}
}

func TestOfferSubmitHintWhenSignedOut(t *testing.T) {
	seen, _, files := offerSetup(t, false, "")
	interactive(t, "y\n")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results"}, files, false, &out)
	if !strings.Contains(out.String(), "To submit these, run `isometron login`, then `isometron submit isometron-results`.") || len(*seen) != 0 {
		t.Errorf("sent %d:\n%s", len(*seen), out.String())
	}
}

func TestSubmissionFailureKeepsRunExitCode(t *testing.T) {
	// offerSubmit returns nothing, so a refused submission can't change run's
	// exit code; it says the results are saved and how to send them again.
	_, _, files := offerSetup(t, true, "token_expired")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results", submit: true}, files, false, &out)
	if !strings.Contains(out.String(), "Your results are saved in isometron-results") {
		t.Errorf("output:\n%s", out.String())
	}
}

func TestInterruptedRunNeverSubmits(t *testing.T) {
	seen, _, files := offerSetup(t, true, "")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results", submit: true}, files, true, &out)
	if len(*seen) != 0 {
		t.Errorf("sent %d after Ctrl-C", len(*seen))
	}
	if !strings.Contains(out.String(), "isometron submit isometron-results") {
		t.Errorf("no way to send them later:\n%s", out.String())
	}
}

func TestOfferSilentInScriptsEvenWhenSignedOut(t *testing.T) {
	_, _, files := offerSetup(t, false, "")
	var out bytes.Buffer
	offerSubmit(runOptions{out: "isometron-results"}, files, false, &out)
	if out.Len() != 0 {
		t.Errorf("printed in a script:\n%s", out.String())
	}
}

func TestRunSubmitChecksTheAddressUpFront(t *testing.T) {
	var out, errb bytes.Buffer
	code := Main([]string{"run", "--submit", "--url", "http://192.168.1.5:8000", "--no-update-check", "--models", "qwen3-4b"}, &out, &errb)
	if code != 2 || !strings.Contains(errb.String(), "Use https://") {
		t.Errorf("exit %d:\n%s%s", code, out.String(), errb.String())
	}
	if strings.Contains(out.String(), "Machine:") {
		t.Error("the run started before the address was checked")
	}
}

func withServing(t *testing.T, states map[string]procs.State) {
	t.Helper()
	old := servingCheck
	servingCheck = func(_ context.Context, name string) procs.State {
		if s, ok := states[name]; ok {
			return s
		}
		return procs.Unknown
	}
	t.Cleanup(func() { servingCheck = old })
}

// An open app with nothing loaded is mentioned, but doesn't stop or warn (maintainer, 2026-12-23).
func TestIdleOllamaIsLoggedNotWarned(t *testing.T) {
	noNetwork(t)
	withProcesses(t, "/Applications/Ollama.app/Contents/Resources/ollama serve", nil)
	withServing(t, map[string]procs.State{"Ollama": procs.NotServing})
	isInteractive = func() bool { return true }
	defer func() { isInteractive = func() bool { return false } }()
	stdin = strings.NewReader("") // a prompt would read EOF and stop the run
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	all := out.String() + errb.String()
	if !strings.Contains(all, "Ollama is running with no model loaded, so it won't affect the results.") {
		t.Errorf("no note:\n%s", all)
	}
	if strings.Contains(all, "WARNING") || strings.Contains(all, "Continue anyway") || strings.Contains(all, "another model server was running") {
		t.Errorf("warned about an idle app:\n%s", all)
	}
	// The run goes on (to the download, which fails here: tests have no network).
	if !strings.Contains(all, "downloading") {
		t.Errorf("the run should go on:\n%s", all)
	}
}

func TestLoadedOllamaStillWarns(t *testing.T) {
	noNetwork(t)
	withProcesses(t, "/usr/local/bin/ollama serve", nil)
	withServing(t, map[string]procs.State{"Ollama": procs.IsServing})
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	if !strings.Contains(out.String(), "WARNING: another model server is running: Ollama") {
		t.Errorf("no warning:\n%s", out.String())
	}
}

func TestUnknownLMStudioWarnsWithNote(t *testing.T) {
	noNetwork(t)
	withProcesses(t, "/Applications/LM Studio.app/Contents/MacOS/LM Studio", nil)
	withServing(t, map[string]procs.State{"LM Studio": procs.Unknown})
	var out, errb bytes.Buffer
	Main([]string{"run", "--models", "qwen3-4b", "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	if !strings.Contains(out.String(), "(LM Studio is open; if a model is loaded it uses memory)") {
		t.Errorf("no LM Studio note:\n%s", out.String())
	}
}

// Review focus 5: what the log didn't say is reported under the summary.
func TestNotRecordedNotes(t *testing.T) {
	model := 2680.0
	obs := &bench.Observed{Backend: "Metal", LayersUnknown: true}
	results := []bench.DepthResult{
		{Depth: 0, Status: "ok", Memory: &bench.Memory{ModelMiB: &model}},
		{Depth: 8192, Status: "did_not_fit", Reason: "out of memory", Memory: &bench.Memory{}},
	}
	got := notRecordedNotes("qwen3-4b", obs, results)
	want := []string{
		"qwen3-4b: llama.cpp's log didn't say how many layers ran on the GPU, so that wasn't recorded",
		"qwen3-4b: llama.cpp's log didn't show the context cache and working buffers at depth 0, so they weren't recorded",
	}
	if !slices.Equal(got, want) {
		t.Errorf("notes = %q\nwant %q", got, want)
	}
	if got := notRecordedNotes("qwen3-4b", &bench.Observed{Backend: "Metal"}, nil); len(got) != 0 {
		t.Errorf("all recorded: %q", got)
	}
}

// Spec v0.2 section 10: "slowed during measurement" is a note (compared as
// normal), shown once per model with every depth where it applies.
func TestSlowedNote(t *testing.T) {
	steady := &bench.Metric{SamplesTPS: []float64{35, 36, 36.3, 36.2, 36.4, 36.3, 36.3}}
	slowed := &bench.Metric{SamplesTPS: []float64{35, 36, 36.3, 36.2, 36.0, 34.0, 33.0}}
	results := []bench.DepthResult{
		{Depth: 0, Status: "ok", PP: steady, TG: steady},
		{Depth: 8192, Status: "ok", PP: slowed, TG: steady},
		{Depth: 32768, Status: "ok", PP: steady, TG: slowed},
	}
	want := "qwen3-4b: slowed during measurement at 8K and 32K (the machine slowed as it heated; the result is still compared)"
	if got := slowedNote("qwen3-4b", results); got != want {
		t.Errorf("got %q\nwant %q", got, want)
	}
	if got := slowedNote("qwen3-4b", results[:1]); got != "" {
		t.Errorf("no slowed depth: got %q", got)
	}
}

// The note appears under the summary of a real run, prefixed "Note:".
func TestRunPrintsSlowedNote(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	const settings = `"backends":"MTL,BLAS","n_batch":2048,"n_ubatch":512,"n_threads":4,"type_k":"f16","type_v":"f16","split_mode":"layer"`
	bin := benchScript(t, `echo '[{"n_prompt":512,"n_gen":0,`+settings+`,"samples_ts":[300,310,316,317,316,318,317]},{"n_prompt":0,"n_gen":128,`+settings+`,"samples_ts":[35,36,36.3,36.2,36.0,34.0,33.0]}]'
echo "load_tensors: offloaded 37/37 layers to GPU" >&2; echo "llama_context: flash_attn = enabled" >&2
`)
	var stdout, errb bytes.Buffer
	if code := Main([]string{"run", "--yes", "--no-sustained", "--models", "qwen3-4b", "--out", t.TempDir(), "--no-update-check", "--llama-bench", bin}, &stdout, &errb); code != 0 {
		t.Fatalf("exit %d:\n%s%s", code, stdout.String(), errb.String())
	}
	want := "\nNote: qwen3-4b: slowed during measurement at 0, 8K and 32K (the machine slowed as it heated; the result is still compared)\n"
	if !strings.Contains(stdout.String(), want) {
		t.Errorf("output lacks %q:\n%s", want, stdout.String())
	}
}

// Models left out of the default run because they need more memory are
// named before benchmarking (the 16 GB Mac: 12 GiB usable). Not with
// --models, which asks about each requested model that doesn't fit.
func TestDefaultRunNamesModelsThatDontFit(t *testing.T) {
	m4Machine(t)
	machine, _ := detectMachine()
	var out strings.Builder
	models, _, err := selectModels(runOptions{}, machine, &out)
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, m := range models {
		ids = append(ids, m.ID)
	}
	if !slices.Equal(ids, []string{"qwen3-4b", "qwen3.5-9b"}) {
		t.Errorf("models = %v", ids)
	}
	want := "Not running gpt-oss-20b, qwen3.8-27b, gemma4-26b-a4b and gpt-oss-120b: they need more memory than this machine has (12.9 GB usable).\n"
	if out.String() != want {
		t.Errorf("output = %q\nwant     %q", out.String(), want)
	}

	// Usable memory not detected (0): say so, not "0.0 GB usable".
	got0 := notRunningLine([]string{"qwen3-4b", "gpt-oss-120b"}, 0)
	if want := "Not running qwen3-4b and gpt-oss-120b: this machine's memory couldn't be detected. Choose models with --models."; got0 != want {
		t.Errorf("usable 0: got %q, want %q", got0, want)
	}

	// One model left out reads in the singular; with --models, the line isn't printed.
	got := notRunningLine([]string{"gpt-oss-120b"}, 16<<30)
	if want := "Not running gpt-oss-120b: it needs more memory than this machine has (17.2 GB usable)."; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	out.Reset()
	if _, _, err := selectModels(runOptions{models: "qwen3-4b", yes: true}, machine, &out); err != nil || strings.Contains(out.String(), "Not running") {
		t.Errorf("--models qwen3-4b: err %v, output %q", err, out.String())
	}
}

// Spec v0.2 section 5 defines a 10-minute sustained test, so one that fails
// partway (here at 9 minutes 12 seconds, on llama-bench's third run) saves
// nothing; the message says when and why, and the models are still measured.
func TestSustainedFailureIsExplained(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	dir := t.TempDir()
	count, calls := filepath.Join(dir, "count"), filepath.Join(dir, "calls")
	const settings = `"backends":"MTL,BLAS","n_batch":2048,"n_ubatch":512,"n_threads":4,"type_k":"f16","type_v":"f16","split_mode":"layer"`
	bin := benchScript(t, `echo "$@" >> "`+calls+`"
case " $* " in
*" -p 0 "*)
  echo x >> "`+count+`"
  if [ "$(wc -l < "`+count+`")" -ge 3 ]; then
    echo "ggml_cuda_compute_forward: some start-up line" >&2
    echo "CUDA error: an illegal memory access was encountered" >&2
    exit 1
  fi
  echo '[{"n_prompt":0,"n_gen":128,`+settings+`,"samples_ts":[36.5]}]' ;;
*) echo '[{"n_prompt":512,"n_gen":0,`+settings+`,"samples_ts":[300,310,316,317,316,318,317]},{"n_prompt":0,"n_gen":128,`+settings+`,"samples_ts":[35,36,36.3,36.2,36.4,36.3,36.3]}]'
   echo "load_tensors: offloaded 37/37 layers to GPU" >&2; echo "llama_context: flash_attn = enabled" >&2 ;;
esac
`)
	oldD, oldNow := bench.SustainedDuration, bench.Now
	t.Cleanup(func() { bench.SustainedDuration, bench.Now = oldD, oldNow })
	bench.SustainedDuration = 10 * time.Minute
	base, n := time.Date(2026, 12, 31, 9, 0, 0, 0, time.UTC), 0
	bench.Now = func() time.Time { // start, then each run ends 3 min 4 s later
		at := base.Add(time.Duration(n) * (3*time.Minute + 4*time.Second))
		n++
		return at
	}
	out := filepath.Join(t.TempDir(), "results")
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if code != 1 {
		t.Errorf("exit %d, want 1 (a part of the run failed)", code)
	}
	want := "Sustained test failed after 9 minutes 12 seconds: llama-bench exited with status 1: CUDA error: an illegal memory access was encountered. " +
		"No sustained result was saved, because the spec measures 10 minutes. The models will still be measured.\n"
	if !strings.Contains(errb.String(), want) {
		t.Errorf("stderr lacks\n%q\nstdout+stderr:\n%s", want, all)
	}
	// The summary repeats it, so it isn't lost in a long run's scrollback:
	// after the table, before "Results saved to".
	so := stdout.String()
	line := "\nSustained test: failed after 9 minutes 12 seconds (no result saved).\n"
	table, at, saved := strings.Index(so, "qwen3-4b: done in"), strings.Index(so, line), strings.Index(so, "Results saved to")
	if at < 0 || at < table || saved < at || strings.Count(so, "Sustained test: failed") != 1 {
		t.Errorf("want %q once under the summary:\n%s", line, so)
	}
	entries, _ := os.ReadDir(out)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if len(names) != 1 || !strings.HasSuffix(names[0], "_qwen3-4b.json") {
		t.Errorf("result files = %v, want only the qwen3-4b file (no sustained file)", names)
	}
	if lines := callLines(t, calls); len(lines) != 6 {
		t.Errorf("llama-bench calls = %d, want 3 sustained runs then 3 depths:\n%s", len(lines), strings.Join(lines, "\n"))
	}
}

// A sustained test that failed before llama-bench ran (the model couldn't be
// prepared) or whose result couldn't be written has no duration to give.
func TestSustainedFailedLine(t *testing.T) {
	if got, want := sustainedFailedLine(""), "Sustained test: failed (no result saved)."; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got, want := sustainedFailedLine("12 seconds"), "Sustained test: failed after 12 seconds (no result saved)."; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// How long a failed sustained test ran, in words.
func TestElapsedWords(t *testing.T) {
	for d, want := range map[time.Duration]string{
		0:                                      "less than a second",
		500 * time.Millisecond:                 "less than a second",
		time.Second:                            "1 second",
		12 * time.Second:                       "12 seconds",
		time.Minute:                            "1 minute",
		time.Minute + time.Second:              "1 minute 1 second",
		9*time.Minute + 12*time.Second:         "9 minutes 12 seconds",
		9*time.Minute + 12900*time.Millisecond: "9 minutes 12 seconds",
		75 * time.Minute:                       "75 minutes",
	} {
		if got := elapsedWords(d); got != want {
			t.Errorf("elapsedWords(%s) = %q, want %q", d, got, want)
		}
	}
}
