package cli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/fit"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/modelfiles"
	"github.com/isometron/cli/internal/procs"
	"github.com/isometron/cli/internal/prompt"
	"github.com/isometron/cli/internal/result"
	"github.com/isometron/cli/internal/sensors"
	"github.com/isometron/cli/internal/spec"
	"github.com/isometron/cli/internal/submit"
	"github.com/isometron/cli/internal/summary"
	"github.com/isometron/cli/internal/update"
	"github.com/isometron/cli/internal/version"
)

// servingCheck asks a found Ollama or LM Studio whether a model is loaded; a
// variable so tests never reach a real one.
var servingCheck = procs.Serving

// stdin, isInteractive and listProcesses are variables so tests can replace them.
var (
	stdin         io.Reader = os.Stdin
	isInteractive           = prompt.StdinIsTerminal
	listProcesses           = func() (string, error) {
		out, err := exec.Command("ps", "-A", "-o", "args=").Output()
		return string(out), err
	}
)

type runOptions struct {
	models        string
	modelsDir     string
	out           string
	llamaBench    string
	noUpdateCheck bool
	yes           bool
	submit        bool
	url           string
	noSustained   bool
}

// detectMachine is hw.Detect, a variable so tests can choose the machine.
var detectMachine = hw.Detect

// readSensors is sensors.Read, a variable so tests never run the real tools.
var readSensors = sensors.Read

func runRun(args []string, stdout, stderr io.Writer) int {
	var o runOptions
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&o.models, "models", "", "comma-separated model IDs (default: every standard model that fits)")
	fs.StringVar(&o.modelsDir, "models-dir", os.Getenv("ISOMETRON_MODELS_DIR"), "folder with model files you already have (env ISOMETRON_MODELS_DIR)")
	fs.StringVar(&o.out, "out", "isometron-results", "folder for result files")
	fs.StringVar(&o.llamaBench, "llama-bench", "", "path to llama-bench (default: llama-bench on PATH)")
	fs.BoolVar(&o.noUpdateCheck, "no-update-check", os.Getenv("ISOMETRON_NO_UPDATE_CHECK") == "1", "skip checking for a newer CLI")
	fs.BoolVar(&o.yes, "yes", false, "answer every question with its default (for scripts)")
	fs.BoolVar(&o.submit, "submit", false, "submit the results to the platform when done, without asking")
	fs.StringVar(&o.url, "url", "", "platform address for submitting (env ISOMETRON_API_URL; default "+defaultAPIURL+")")
	fs.BoolVar(&o.noSustained, "no-sustained", false, "skip the 10-minute sustained test")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	// With --submit, check where results will go before an hour of benchmarking.
	if o.submit {
		if err := submit.CheckURL(platformURL(o.url)); err != nil {
			fmt.Fprintln(stderr, err)
			return 2
		}
		if _, _, err := credentialFor(platformURL(o.url)); err != nil {
			fmt.Fprintln(stderr, err)
			return 2
		}
	}
	if err := modelfiles.CheckModelsDir(o.modelsDir); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}

	if !o.noUpdateCheck && !checkForUpdate(o, stdout) {
		return 1
	}

	machine, err := detectMachine()
	if err != nil {
		fmt.Fprintf(stderr, "Could not detect this machine: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "Machine: %s, %s %s\n", machine.Summary(), machine.OS, machine.OSVersion)
	if machine.CPULimit > 0 {
		fmt.Fprintf(stdout, "Threads: %d (the CPUs this process may use; llama.cpp's default would use more)\n", machine.CPULimit)
	}
	fmt.Fprintln(stdout)

	models, confirmed, err := selectModels(o, machine, stdout)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if len(models) == 0 {
		fmt.Fprintln(stdout, "No models to run.")
		return 1
	}

	benchPath, err := bench.Find(o.llamaBench)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	build, err := bench.Probe(benchPath)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	fmt.Fprintf(stdout, "llama.cpp %s (build %d, commit %s) at %s\n", build.Version, build.Number, build.Commit, benchPath)
	if !acceptBuild(o, build, stdout, stderr) {
		return 1
	}
	servers, ok := acceptOtherServers(o, stdout, stderr)
	if !ok {
		return 1
	}
	sustainedModel, runSustained := sustainedModelFor(o, machine, stdout)
	downloads := models
	if runSustained && !slices.ContainsFunc(models, func(m spec.Model) bool { return m.ID == sustainedModel.ID }) {
		downloads = append([]spec.Model{sustainedModel}, models...)
	}
	cacheDir := modelfiles.ModelsCacheDir()
	if free, ok := modelfiles.FreeBytes(cacheDir); ok {
		if w := diskSpaceWarning(modelfiles.DownloadSize(downloads, o.modelsDir), free, cacheDir); w != "" {
			fmt.Fprint(stdout, w)
		}
	}
	fmt.Fprintln(stdout)

	// Ctrl-C or `kill` stops the running llama-bench; finished models keep
	// their result files. After the first signal the default handling comes
	// back, so a second Ctrl-C exits at once (e.g. during a long hash check).
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() { <-ctx.Done(); stop() }()
	interrupted := func(id string) bool {
		if ctx.Err() == nil {
			return false
		}
		fmt.Fprintf(stderr, "%s: interrupted; no result file written\n", id)
		return true
	}
	scrubber := result.CurrentScrubber()
	usable := fit.UsableMemory(machine)

	var rows []summary.Row
	var notes []string       // printed as warnings under the summary
	var slowedNotes []string // printed as notes under the summary
	var written []string
	if len(servers) > 0 {
		notes = append(notes, otherServerNote(servers))
	}
	failed := false
	// The summary's sustained line: the result, or that the test failed.
	var sustainedLine string
	sustainedSaved := false
	if runSustained {
		file, line, ok := sustained(ctx, o, machine, build, benchPath, sustainedModel, scrubber, stdout, stderr)
		if ctx.Err() != nil {
			fmt.Fprintln(stderr, "sustained test: interrupted; no result file written")
			offerSubmit(o, nil, true, stdout)
			return 1
		}
		if !ok {
			failed = true
		}
		if file != "" {
			written = append(written, file)
		}
		sustainedLine, sustainedSaved = line, ok
	}
	for _, m := range models {
		path, err := prepareModel(ctx, m, o.modelsDir, stdout)
		if interrupted(m.ID) {
			failed = true
			break
		}
		if err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", m.ID, err)
			failed = true
			continue
		}

		fmt.Fprintln(stdout, benchmarkingLine(m.ID))
		started := time.Now()
		var depthStarted time.Time
		progress := func(depth int, done *bench.DepthResult) {
			now := time.Now()
			if done == nil {
				depthStarted = now
			}
			fmt.Fprintln(stdout, progressLine(m.ID, depth, done, now, now.Sub(depthStarted)))
		}
		cooling := func(depth int, pause time.Duration) {
			fmt.Fprintln(stdout, coolingLine(m.ID, depth, pause))
		}
		// A model the user confirmed despite "likely won't fit" is attempted
		// at every depth: a real out-of-memory is recorded as "did not fit".
		fits := fitsAt(m, usable)
		if confirmed[m.ID] {
			fits = nil
		}
		results, observed, rawLog, err := bench.RunModel(ctx, benchPath, path, m.MaxContext, bench.Options{Progress: progress, Cooling: cooling, Sensors: readSensors, Fits: fits, Threads: machine.CPULimit})
		if interrupted(m.ID) {
			failed = true
			break
		}
		if err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", m.ID, err)
			failed = true
			continue
		}

		r := result.New(machine, m, build, observed, results, rawLog, scrubber, started)
		file, err := result.Write(r, o.out)
		if err != nil {
			fmt.Fprintf(stderr, "%s: writing result: %v\n", m.ID, err)
			failed = true
			continue
		}
		written = append(written, file)
		fmt.Fprintf(stdout, "%s: done in %s, saved %s\n", m.ID, time.Since(started).Round(time.Second), file)

		for _, f := range r.Flags {
			if f == result.FlagCPUFallback {
				fmt.Fprint(stdout, cpuFallbackBox(m.ID, observed))
			}
		}
		notes = append(notes, runNotes(m.ID, r.Flags, r.Warnings)...)
		notes = append(notes, notRecordedNotes(m.ID, observed, results)...)
		if n := slowedNote(m.ID, results); n != "" {
			slowedNotes = append(slowedNotes, n)
		}
		row := summary.Row{ModelID: m.ID, Results: results}
		if observed != nil {
			row.Backend = observed.Backend
		}
		rows = append(rows, row)
	}

	// Without models or a sustained result there is no summary, and a
	// failed sustained test has already said so.
	if len(rows) > 0 || sustainedSaved {
		fmt.Fprintln(stdout)
		if len(rows) > 0 {
			fmt.Fprint(stdout, summary.Table(machine, build, rows))
		}
		if sustainedLine != "" {
			if len(rows) > 0 {
				fmt.Fprintln(stdout)
			}
			fmt.Fprintln(stdout, sustainedLine)
		}
		for _, n := range notes {
			fmt.Fprintln(stdout, "Warning: "+n)
		}
		for _, n := range slowedNotes {
			fmt.Fprintln(stdout, "Note: "+n)
		}
		fmt.Fprintf(stdout, "\nResults saved to %s\n", o.out)
	}
	offerSubmit(o, written, ctx.Err() != nil, stdout)
	if failed {
		return 1
	}
	return 0
}

// sustainedModelID is the model the sustained test uses (spec v0.2 section 5).
const sustainedModelID = "qwen3-4b"

// sustainedModelFor says whether the sustained test runs, and with which
// model: not with --no-sustained, and not on a machine its model won't fit.
func sustainedModelFor(o runOptions, machine hw.Machine, stdout io.Writer) (spec.Model, bool) {
	if o.noSustained {
		return spec.Model{}, false
	}
	m, ok := spec.ByID(sustainedModelID)
	if !ok {
		return spec.Model{}, false
	}
	if !fit.Fits(m, fit.UsableMemory(machine)) {
		fmt.Fprintf(stdout, "Skipping the sustained test: %s likely won't fit on this machine.\n", m.ID)
		return spec.Model{}, false
	}
	return m, true
}

// sustained runs the sustained test (after the cool-down) and writes its
// result file. It returns the file written ("" if none), the summary line,
// and ok. ok is false when it failed; line is then the failure line, or ""
// when interrupted (the caller checks ctx for Ctrl-C).
func sustained(ctx context.Context, o runOptions, machine hw.Machine, build bench.Build, benchPath string, m spec.Model, sc result.Scrubber, stdout, stderr io.Writer) (file, line string, ok bool) {
	path, err := prepareModel(ctx, m, o.modelsDir, stdout)
	if ctx.Err() != nil {
		return "", "", false
	}
	if err != nil {
		fmt.Fprintf(stderr, "sustained test: %s: %v\n", m.ID, err)
		return "", sustainedFailedLine(""), false
	}
	fmt.Fprintf(stdout, "Sustained test: cooling down (%d s)\n", int(bench.Cooldown.Seconds()))
	if bench.Sleep(ctx, bench.Cooldown) != nil {
		return "", "", false
	}
	started := time.Now()
	fmt.Fprintf(stdout, "Sustained test: 10 minutes of writing with %s (started %s)\n", m.ID, started.Format("15:04"))
	before := readSensors(ctx)
	progress := func(minutes int, tps float64) {
		fmt.Fprintln(stdout, sustainedProgressLine(minutes, bench.SustainedDuration, tps))
	}
	st, err := bench.Sustained(ctx, benchPath, path, bench.SustainedDuration, machine.CPULimit, progress)
	if ctx.Err() != nil {
		return "", "", false
	}
	st.SensorsBefore, st.SensorsAfter = before, readSensors(ctx)
	if ctx.Err() != nil { // Ctrl-C while the sensors were read: write nothing
		return "", "", false
	}
	if err != nil {
		// Spec v0.2 section 5 measures 10 minutes, so a part isn't saved.
		ran := time.Duration(st.DurationS * float64(time.Second))
		fmt.Fprintf(stderr, "Sustained test failed after %s: %s. No sustained result was saved, because the spec measures 10 minutes. The models will still be measured.\n",
			elapsedWords(ran), strings.TrimRight(err.Error(), ". "))
		return "", sustainedFailedLine(elapsedWords(ran)), false
	}
	r := result.NewSustained(machine, m, build, st, sc, started)
	file, err = result.WriteSustained(r, o.out)
	if err != nil {
		fmt.Fprintf(stderr, "sustained test: writing result: %v\n", err)
		return "", sustainedFailedLine(""), false
	}
	line = summary.SustainedLine(st)
	fmt.Fprintf(stdout, "%s; saved %s\n", line, file)
	return file, line, true
}

// sustainedFailedLine is the summary's line for a failed sustained test,
// with how long it ran when it got that far ("" otherwise).
func sustainedFailedLine(ran string) string {
	if ran == "" {
		return "Sustained test: failed (no result saved)."
	}
	return "Sustained test: failed after " + ran + " (no result saved)."
}

// runNotes are the warnings about one model repeated under the summary table,
// so they aren't lost in the scrollback of a long run.
func runNotes(modelID string, flags, warnings []string) []string {
	var notes []string
	if slices.Contains(flags, result.FlagCPUFallback) {
		notes = append(notes, fmt.Sprintf("%s: did not run fully on the GPU (flagged %s; it won't be compared)", modelID, result.FlagCPUFallback))
	}
	if slices.Contains(warnings, result.WarnUnstable) {
		notes = append(notes, fmt.Sprintf("%s: unstable (a metric varied by more than 10%% across repeats 3-7; close other apps and run again)", modelID))
	}
	return notes
}

// slowedNote is the note for a model with any measurement "slowed during
// measurement" (spec v0.2 section 10), naming its depths; "" when none.
func slowedNote(modelID string, results []bench.DepthResult) string {
	var depths []string
	for _, d := range results {
		if d.Status != "ok" {
			continue
		}
		if slices.Contains(result.MetricNotes(d.PP), result.NoteSlowed) || slices.Contains(result.MetricNotes(d.TG), result.NoteSlowed) {
			depths = append(depths, summary.DepthLabel(d.Depth))
		}
	}
	if len(depths) == 0 {
		return ""
	}
	return fmt.Sprintf("%s: slowed during measurement at %s (the machine slowed as it heated; the result is still compared)", modelID, procs.JoinNames(depths))
}

// fitsAt predicts, before each depth, whether model fits in usable bytes
// (spec v0.2 section 6).
func fitsAt(m spec.Model, usable int64) func(int) (bool, int64, int64) {
	return func(depth int) (bool, int64, int64) { return fit.DepthFits(m, depth, usable) }
}

// notRecordedNotes say which settings and memory figures llama.cpp's log
// didn't show (a changed log format), so they weren't recorded. Memory is
// only expected from depths that ran to the end.
func notRecordedNotes(modelID string, o *bench.Observed, results []bench.DepthResult) []string {
	var notes []string
	if o != nil && o.LayersUnknown {
		notes = append(notes, fmt.Sprintf("%s: llama.cpp's log didn't say how many layers ran on the GPU, so that wasn't recorded", modelID))
	}
	if o != nil && o.FlashAttentionUnknown {
		notes = append(notes, fmt.Sprintf("%s: llama.cpp's log didn't say whether flash attention was on, so that wasn't recorded", modelID))
	}
	for _, d := range results {
		if d.Status != "ok" || d.Memory == nil {
			continue
		}
		missing := d.Memory.Missing()
		if len(missing) == 0 {
			continue
		}
		what, verb := missing[0], "it wasn't"
		if len(missing) > 1 {
			what, verb = strings.Join(missing[:len(missing)-1], ", ")+" and "+missing[len(missing)-1], "they weren't"
		}
		notes = append(notes, fmt.Sprintf("%s: llama.cpp's log didn't show the %s at depth %s, so %s recorded", modelID, what, summary.DepthLabel(d.Depth), verb))
	}
	return notes
}

// cpuFallbackBox is the loud warning for a machine with a GPU that ran on the CPU.
func cpuFallbackBox(modelID string, o *bench.Observed) string {
	layers := fmt.Sprintf("backend %s, %d/%d layers on the GPU", o.Backend, o.LayersOffloaded, o.LayersTotal)
	if o.LayersUnknown {
		layers = fmt.Sprintf("backend %s (layers on the GPU not recorded)", o.Backend)
	}
	return box(
		"WARNING: "+modelID+" did not run fully on the GPU",
		layers,
		"This result is flagged cpu_fallback and won't be compared.",
		"Check that llama.cpp was built with GPU support.",
	)
}

// box draws lines inside an ASCII frame so a warning stands out.
func box(lines ...string) string {
	width := 0
	for _, l := range lines {
		width = max(width, utf8.RuneCountInString(l))
	}
	var b strings.Builder
	b.WriteString("+" + strings.Repeat("-", width+2) + "+\n")
	for _, l := range lines {
		fmt.Fprintf(&b, "| %s%s |\n", l, strings.Repeat(" ", width-utf8.RuneCountInString(l)))
	}
	b.WriteString("+" + strings.Repeat("-", width+2) + "+\n")
	return b.String()
}

// acceptBuild warns when llama-bench isn't the pinned build. The spec doesn't
// enforce the pin (the build is recorded in every result), so scripts
// (non-interactive or --yes) continue; at a terminal it asks (default no).
func acceptBuild(o runOptions, build bench.Build, stdout, stderr io.Writer) bool {
	got := "b" + strconv.Itoa(build.Number)
	if got == bench.PinnedBuild {
		return true
	}
	fmt.Fprint(stdout, box(
		fmt.Sprintf("WARNING: this is llama.cpp %s; spec v%s flagship results use %s.", got, spec.Version, bench.PinnedName),
		"Results from different builds may not be comparable.",
		fmt.Sprintf("Install it from %s and pass --llama-bench PATH.", bench.ReleasesURL),
	))
	if !isInteractive() || o.yes {
		fmt.Fprintf(stdout, "Continuing with llama.cpp %s; the build is recorded in each result.\n", got)
		return true
	}
	if prompt.Confirm(stdin, stdout, fmt.Sprintf("Continue with llama.cpp %s anyway?", got), true, false, false) {
		return true
	}
	fmt.Fprintf(stderr, "Stopped. Run again with --llama-bench pointing to %s.\n", bench.PinnedName)
	return false
}

// acceptOtherServers warns when another model server is running, since it
// holds memory and competes for memory bandwidth. Scripts (non-interactive or
// --yes) continue; at a terminal it asks (default no). It returns the servers
// found, and false only when the user chose to stop. A process list that
// can't be read is ignored.
func acceptOtherServers(o runOptions, stdout, stderr io.Writer) ([]string, bool) {
	ps, err := listProcesses()
	if err != nil {
		return nil, true
	}
	var servers []string
	lmStudioUnknown := false
	for _, name := range procs.OtherServers(ps) {
		switch servingCheck(context.Background(), name) {
		case procs.NotServing:
			// Open with nothing loaded: say we saw it, but it doesn't affect results.
			fmt.Fprintf(stdout, "%s is running with no model loaded, so it won't affect the results.\n", name)
			continue
		case procs.Unknown:
			lmStudioUnknown = lmStudioUnknown || name == "LM Studio"
		}
		servers = append(servers, name)
	}
	if len(servers) == 0 {
		return nil, true
	}
	names := procs.JoinNames(servers)
	lines := []string{
		"WARNING: another model server is running: " + names,
		"It holds memory and competes for memory bandwidth, which can slow",
		"the benchmark or make larger depths not fit. Quit it for a fair result.",
	}
	if lmStudioUnknown {
		lines = append(lines, "(LM Studio is open; if a model is loaded it uses memory)")
	}
	fmt.Fprint(stdout, box(lines...))
	if !isInteractive() || o.yes {
		fmt.Fprintf(stdout, "Continuing with %s running.\n", names)
		return servers, true
	}
	if prompt.Confirm(stdin, stdout, "Continue anyway?", true, false, false) {
		return servers, true
	}
	fmt.Fprintf(stderr, "Stopped. Quit %s and run again.\n", names)
	return nil, false
}

// otherServerNote repeats the other-server warning under the summary table.
func otherServerNote(servers []string) string {
	return fmt.Sprintf("another model server was running (%s), so these results may be slower than this machine can do", procs.JoinNames(servers))
}

// updateAPIBase is a variable so tests can point it at a fake server.
var updateAPIBase = update.DefaultAPIBase

// checkForUpdate prints a notice when a newer CLI exists and asks whether to
// continue (default no). Scripts (non-interactive or --yes) continue.
// It returns false only when the user chose to stop.
func checkForUpdate(o runOptions, stdout io.Writer) bool {
	n, _ := update.Check(context.Background(), version.Version, updateAPIBase, modelfiles.CacheDir(), time.Now())
	if n == nil {
		return true
	}
	fmt.Fprintf(stdout, "This CLI is out of date: you have v%s, and v%s is available.\n", version.Version, n.Latest)
	fmt.Fprintf(stdout, "Download: %s\n", n.URL)
	if n.LatestSpec != "" && n.LatestSpec != spec.Version {
		fmt.Fprintf(stdout, "The new version uses spec v%s. Results from v%s won't be compared with v%s results.\n", n.LatestSpec, spec.Version, n.LatestSpec)
	}
	if !isInteractive() || o.yes {
		fmt.Fprintln(stdout, "Continuing (non-interactive).")
		fmt.Fprintln(stdout)
		return true
	}
	if prompt.Confirm(stdin, stdout, fmt.Sprintf("Continue with v%s anyway?", version.Version), true, false, false) {
		fmt.Fprintln(stdout)
		return true
	}
	return false
}

// benchmarkingLine starts a model, saying how long it may take. Measured with
// llama.cpp v1.2.0: a whole model took ~14-26 min on an M4 MacBook Air, where
// 32K alone took 20 min; on fast GPUs 32K isn't the longest (an A100: depth 0
// with the first load 1m14s, 32K 22s), so only laptops are named.
func benchmarkingLine(modelID string) string {
	return modelID + ": benchmarking at depths 0, 8K, 32K. On laptops 32K takes the longest (20 minutes or more)."
}

// sustainedProgressLine is printed about once a minute during the sustained
// test: a plain line, so it reads the same in a terminal and in a log.
func sustainedProgressLine(minutes int, total time.Duration, tps float64) string {
	return fmt.Sprintf("Sustained test: %d of %d minutes, %.1f t/s in the last minute", minutes, int(total.Minutes()), tps)
}

// coolingLine announces the pause before a depth (spec v0.2 section 4).
func coolingLine(modelID string, depth int, pause time.Duration) string {
	return fmt.Sprintf("%s: cooling down (%d s) before depth %s", modelID, int(pause.Seconds()), summary.DepthLabel(depth))
}

// progressLine is one line of per-depth progress: a start (done == nil) or a result.
func progressLine(modelID string, depth int, done *bench.DepthResult, now time.Time, took time.Duration) string {
	label := summary.DepthLabel(depth)
	switch {
	case done == nil:
		return fmt.Sprintf("%s: depth %s started (%s)", modelID, label, now.Format("15:04"))
	case done.Status == "ok":
		return fmt.Sprintf("%s: depth %s done in %s: PP %s, TG %s", modelID, label, took.Round(time.Second), summary.FormatMetric(done.PP), summary.FormatMetric(done.TG))
	case done.Status == "did_not_fit" && done.Predicted:
		return fmt.Sprintf("%s: depth %s %s; not attempted", modelID, label, summary.DidNotFit(*done))
	case done.Status == "did_not_fit":
		return fmt.Sprintf("%s: depth %s did not fit (%s)", modelID, label, done.Reason)
	default:
		return fmt.Sprintf("%s: depth %s error: %s", modelID, label, done.Reason)
	}
}

// diskSpaceWarning warns before a run whose downloads won't all fit on disk.
// Each download is checked again before it starts, so the run still does
// every model that fits; this just says so up front.
func diskSpaceWarning(need, free int64, dir string) string {
	if need <= free {
		return ""
	}
	return box(
		fmt.Sprintf("WARNING: these models need %.1f GB of downloads; %.1f GB is free", float64(need)/1e9, float64(free)/1e9),
		"in "+dir+".",
		"Models that don't fit on disk will be skipped. Free up space,",
		"set XDG_CACHE_HOME to a bigger disk, or use --models to run fewer.",
	)
}

// selectModels resolves --models (or every model that fits, naming the ones
// left out), asking before running a requested model that likely won't fit.
// confirmed holds the IDs the user said to run anyway: those are attempted at
// every depth, without the per-depth prediction.
func selectModels(o runOptions, machine hw.Machine, stdout io.Writer) (models []spec.Model, confirmed map[string]bool, err error) {
	usable := fit.UsableMemory(machine)
	if o.models == "" {
		var fitting []spec.Model
		var left []string
		for _, m := range spec.Models() {
			if fit.Fits(m, usable) {
				fitting = append(fitting, m)
			} else {
				left = append(left, m.ID)
			}
		}
		if len(left) > 0 {
			fmt.Fprintln(stdout, notRunningLine(left, usable))
		}
		return fitting, nil, nil
	}

	var chosen []spec.Model
	for _, id := range strings.Split(o.models, ",") {
		id = strings.TrimSpace(id)
		m, ok := spec.ByID(id)
		if !ok {
			var ids []string
			for _, sm := range spec.Models() {
				ids = append(ids, sm.ID)
			}
			return nil, nil, fmt.Errorf("unknown model %q; valid IDs: %s", id, strings.Join(ids, ", "))
		}
		if fits, needMiB, _ := fit.DepthFits(m, 0, usable); !fits {
			q := fmt.Sprintf("%s likely won't fit (needs ~%.1f GB plus a 10%% margin, you have %.1f GB usable). Continue?",
				m.ID, float64(needMiB)*(1<<20)/1e9, float64(usable)/1e9)
			if !prompt.Confirm(stdin, stdout, q, isInteractive(), o.yes, false) {
				if !isInteractive() || o.yes {
					fmt.Fprintln(stdout, q+" no")
				}
				fmt.Fprintf(stdout, "Skipping %s.\n", m.ID)
				continue
			}
			if confirmed == nil {
				confirmed = map[string]bool{}
			}
			confirmed[m.ID] = true
		}
		chosen = append(chosen, m)
	}
	return chosen, confirmed, nil
}

// notRunningLine names the standard models a default run leaves out because
// their depth-0 need (with the margin) is more than the usable memory, or
// because the usable memory couldn't be detected (0).
func notRunningLine(ids []string, usable int64) string {
	if usable <= 0 {
		return fmt.Sprintf("Not running %s: this machine's memory couldn't be detected. Choose models with --models.", procs.JoinNames(ids))
	}
	verb := "they need"
	if len(ids) == 1 {
		verb = "it needs"
	}
	return fmt.Sprintf("Not running %s: %s more memory than this machine has (%.1f GB usable).", procs.JoinNames(ids), verb, float64(usable)/1e9)
}

// prepareModel is prepare, a variable so tests can supply a model file.
var prepareModel = prepare

// prepare finds a verified copy of the model's file or downloads it.
func prepare(ctx context.Context, m spec.Model, modelsDir string, stdout io.Writer) (string, error) {
	path, ok, err := modelfiles.Locate(m, modelsDir, stdout)
	var hm *modelfiles.HashMismatchError
	if errors.As(err, &hm) {
		return "", fmt.Errorf("%v\nThis file won't be used. Remove or replace it, or run without --models-dir to download the pinned file", err)
	}
	if err != nil {
		return "", err
	}
	if ok {
		return path, nil
	}
	return modelfiles.Download(ctx, m, stdout)
}

// offerSubmit offers to send the files this run wrote (v0.3 design §6). It asks
// only at a terminal without --yes; --submit sends without asking; signed out,
// it says how to submit later; in scripts it says nothing. After Ctrl-C it
// never sends. It returns nothing on purpose: submitting never changes run's
// exit code, since the results are saved either way.
func offerSubmit(o runOptions, files []string, interrupted bool, stdout io.Writer) {
	if len(files) == 0 {
		return
	}
	later := fmt.Sprintf("`isometron submit%s %s`", urlFlag(o.url), shellArg(o.out))
	if interrupted {
		if o.submit {
			fmt.Fprintf(stdout, "\nStopped, so nothing was submitted. Send these later with %s.\n", later)
		}
		return
	}
	asking := isInteractive() && !o.yes
	if !o.submit && !asking {
		return
	}
	base := platformURL(o.url)
	cred, signedIn, err := credentialFor(base)
	if err != nil {
		fmt.Fprintf(stdout, "\nNot submitting: %v\n", err)
		return
	}
	if !signedIn {
		fmt.Fprintf(stdout, "\nTo submit these, run `isometron login%s`, then %s.\n", urlFlag(o.url), later)
		return
	}
	if err := submit.CheckURL(base); err != nil {
		fmt.Fprintf(stdout, "\nNot submitting: %v\n", err)
		return
	}
	who := "with your token"
	if cred.Source == "login" {
		who = "as " + cred.Login
	}
	what := plural(len(files), "result")
	if o.submit {
		fmt.Fprintf(stdout, "\nSubmitting %s to %s %s.\n", what, base, who)
	} else {
		fmt.Fprintln(stdout)
		if !prompt.Confirm(stdin, stdout, fmt.Sprintf("Submit %s to %s %s?", what, base, who), true, false, false) {
			return
		}
	}
	if !submitFiles(files, base, cred, stdout) {
		fmt.Fprintf(stdout, "Your results are saved in %s; send them again with %s.\n", o.out, later)
	}
}

// shellArg quotes a path for a suggested command only when it needs it.
func shellArg(s string) string {
	if s == "" || strings.ContainsAny(s, " \t'\"$`\\") {
		return strconv.Quote(s)
	}
	return s
}

// urlFlag repeats a non-default --url in a suggested command.
func urlFlag(u string) string {
	if u == "" {
		return ""
	}
	return " --url " + u
}

// elapsedWords says how long something ran, in whole minutes and seconds:
// "9 minutes 12 seconds", "1 minute", "12 seconds", "less than a second".
func elapsedWords(d time.Duration) string {
	secs := int(d / time.Second)
	if secs < 1 {
		return "less than a second"
	}
	unit := func(n int, one string) string {
		if n == 1 {
			return "1 " + one
		}
		return strconv.Itoa(n) + " " + one + "s"
	}
	var parts []string
	if m := secs / 60; m > 0 {
		parts = append(parts, unit(m, "minute"))
	}
	if s := secs % 60; s > 0 {
		parts = append(parts, unit(s, "second"))
	}
	return strings.Join(parts, " ")
}
