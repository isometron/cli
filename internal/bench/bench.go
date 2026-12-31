// Package bench runs llama-bench according to the spec and reads its results.
package bench

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/isometron/cli/internal/sensors"
	"github.com/isometron/cli/internal/spec"
)

// PinnedBuild is the llama.cpp build used for flagship runs: stable release
// PinnedVersion (spec v0.2 section 6). It must match scripts/llama-cpp-version
// (a test checks this).
const (
	PinnedBuild   = "b13368"
	PinnedVersion = "1.2.0"
)

// PinnedName names the pinned build in messages.
const PinnedName = "llama.cpp v" + PinnedVersion + " (build " + PinnedBuild + ")"

// ReleasesURL is the download page for the pinned build. llama.cpp publishes
// the stable release's binaries under its build tag.
const ReleasesURL = "https://github.com/ggml-org/llama.cpp/releases/tag/" + PinnedBuild

// Find returns the llama-bench to use: explicit if given, else the one on PATH.
func Find(explicit string) (string, error) {
	if explicit != "" {
		st, err := os.Stat(explicit)
		if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
			return "", fmt.Errorf("--llama-bench %s is not an executable file", explicit)
		}
		return explicit, nil
	}
	p, err := exec.LookPath("llama-bench")
	if err != nil {
		return "", fmt.Errorf("llama-bench not found. Install %s from %s, then put llama-bench on your PATH or pass --llama-bench PATH", PinnedName, ReleasesURL)
	}
	return p, nil
}

// Build identifies a llama.cpp build.
type Build struct {
	Version string
	Number  int
	Commit  string
}

var versionRe = regexp.MustCompile(`version: (\S+) \(build (\d+), commit ([0-9a-f]+)\)`)

// Probe reads llama-bench's version and confirms it supports context depth (-d).
func Probe(path string) (Build, error) {
	help, helpErr := exec.Command(path, "--help").CombinedOutput()
	if !strings.Contains(string(help), "--n-depth") && helpErr != nil {
		return Build{}, fmt.Errorf("llama-bench at %s failed to start (%v):\n%s", path, helpErr, lastLines(string(help), 3))
	}
	if !strings.Contains(string(help), "--n-depth") {
		return Build{}, fmt.Errorf("%s is too old: it has no -d/--n-depth option. Install %s from %s", path, PinnedName, ReleasesURL)
	}
	out, _ := exec.Command(path, "--version").CombinedOutput()
	m := versionRe.FindStringSubmatch(string(out))
	if m == nil {
		return Build{}, fmt.Errorf("could not read the version of %s", path)
	}
	n, _ := strconv.Atoi(m[2])
	return Build{Version: m[1], Number: n, Commit: m[3]}, nil
}

// DepthResult is the outcome at one depth: Status is "ok" (PP and TG set),
// "did_not_fit" or "error" (Reason set).
// SensorsBefore and SensorsAfter are read just before and after llama-bench
// runs (nil when the depth didn't run or no sensor reader was given).
type DepthResult struct {
	Depth                       int
	Status                      string
	Reason                      string
	PP, TG                      *Metric
	SensorsBefore, SensorsAfter []sensors.Reading
	// Memory is what llama.cpp reserved, read from the depth's log (nil
	// when the depth never ran).
	Memory *Memory
	// Predicted is set on a "did_not_fit" depth that wasn't attempted because
	// its memory need (NeedMiB, without the margin) plus the margin is more
	// than the usable memory (UsableMiB).
	Predicted          bool
	NeedMiB, UsableMiB int64
}

// Progress is called with done == nil when a depth starts running, and with its
// result when the depth ends. A depth skipped without running (beyond the
// model's max context) reports only its result.
type Progress func(depth int, done *DepthResult)

// Cooldown is the pause before each depth (spec v0.2 section 4).
var Cooldown = 60 * time.Second

// Sleep waits for d or until ctx is done, returning ctx's error then. Tests
// replace it so no test waits a real minute.
var Sleep = sleepContext

func sleepContext(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// Options are RunModel's optional callbacks; any may be nil.
type Options struct {
	Progress Progress
	// Cooling is called before the pause that precedes a depth.
	Cooling func(depth int, pause time.Duration)
	// Sensors reads power, temperature and throttle state; it is called just
	// before and just after each depth runs.
	Sensors func(context.Context) []sensors.Reading
	// Fits predicts whether a depth fits in memory, with the need and the
	// usable memory in MiB. A depth predicted not to fit isn't attempted.
	Fits func(depth int) (fits bool, needMiB, usableMiB int64)
	// Threads caps llama.cpp's thread count (hw.CPULimit, spec v0.2 section
	// 6); 0 keeps llama.cpp's default.
	Threads int
}

// RunModel runs llama-bench once per spec depth, after a Cooldown pause.
// observed is nil when no depth ran successfully. rawLog holds each command
// and its full stderr. err is only for failures that prevent running at all,
// including the context ending (Ctrl-C), during a pause or a run.
func RunModel(ctx context.Context, benchPath, modelPath string, maxContext int, opt Options) (results []DepthResult, observed *Observed, rawLog string, err error) {
	var raw strings.Builder
	progress := opt.Progress
	report := func(r DepthResult) {
		results = append(results, r)
		if progress != nil {
			progress(r.Depth, &r)
		}
	}
	for _, depth := range spec.Depths {
		if depth+spec.PromptTokens+spec.GenTokens > maxContext {
			report(DepthResult{Depth: depth, Status: "did_not_fit", Reason: "exceeds model max context"})
			continue
		}
		if opt.Fits != nil {
			if fits, need, usable := opt.Fits(depth); !fits {
				report(DepthResult{Depth: depth, Status: "did_not_fit", Reason: "predicted not to fit", Predicted: true, NeedMiB: need, UsableMiB: usable})
				continue
			}
		}
		if opt.Cooling != nil {
			opt.Cooling(depth, Cooldown)
		}
		if err := Sleep(ctx, Cooldown); err != nil {
			return nil, nil, raw.String(), err
		}
		if progress != nil {
			progress(depth, nil)
		}
		var before, after []sensors.Reading
		if opt.Sensors != nil {
			before = opt.Sensors(ctx)
		}
		args := spec.BenchArgs(modelPath, depth, opt.Threads)
		fmt.Fprintf(&raw, "=== llama-bench %s\n", strings.Join(args, " "))

		var stdout, stderr bytes.Buffer
		cmd := exec.CommandContext(ctx, benchPath, args...)
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		runErr := cmd.Run()
		raw.Write(stderr.Bytes())
		if err := ctx.Err(); err != nil {
			// Ctrl-C killed llama-bench: the interruption is the only message,
			// not a "crashed (signal: killed)" result for this depth.
			return nil, nil, raw.String(), err
		}
		if opt.Sensors != nil {
			after = opt.Sensors(ctx)
		}
		mem := ParseMemory(stderr.String())
		report := func(r DepthResult) {
			r.SensorsBefore, r.SensorsAfter, r.Memory = before, after, &mem
			report(r)
		}

		var exitErr *exec.ExitError
		switch {
		case runErr != nil && !errors.As(runErr, &exitErr):
			return nil, nil, raw.String(), fmt.Errorf("running llama-bench: %w", runErr)
		case runErr != nil && IsOutOfMemory(stderr.String()):
			report(DepthResult{Depth: depth, Status: "did_not_fit", Reason: "out of memory"})
			continue
		case runErr != nil && killedBySignalKill(exitErr):
			// No message from llama.cpp: the system killed it for using too
			// much memory. (Ctrl-C also kills it, but returned above.)
			report(DepthResult{Depth: depth, Status: "did_not_fit", Reason: "out of memory (killed by the system)"})
			continue
		case runErr != nil:
			report(DepthResult{Depth: depth, Status: "error", Reason: failureReason(exitErr, stderr.String())})
			continue
		}

		pp, tg, settings, perr := ParseBenchJSON(stdout.Bytes())
		if perr != nil {
			report(DepthResult{Depth: depth, Status: "error", Reason: perr.Error()})
			continue
		}
		report(DepthResult{Depth: depth, Status: "ok", PP: &pp, TG: &tg})
		if observed == nil {
			fromLog := ParseLog(stderr.String())
			settings.LayersOffloaded, settings.LayersTotal, settings.LayersUnknown = fromLog.LayersOffloaded, fromLog.LayersTotal, fromLog.LayersUnknown
			settings.FlashAttention, settings.FlashAttentionUnknown = fromLog.FlashAttention, fromLog.FlashAttentionUnknown
			observed = &settings
		}
	}
	return results, observed, raw.String(), nil
}

// failureReason says how llama-bench failed: its exit status, or the signal
// that killed it (ggml aborts on CUDA errors, which Go reports as status -1),
// followed by llama.cpp's own error line when there is one.
func failureReason(exitErr *exec.ExitError, stderr string) string {
	reason := fmt.Sprintf("llama-bench exited with status %d", exitErr.ExitCode())
	if exitErr.ExitCode() == -1 {
		reason = fmt.Sprintf("llama-bench crashed (%s)", exitErr.ProcessState)
	}
	if line := ErrorLine(stderr); line != "" {
		reason += ": " + line
	}
	return reason
}

var (
	backendErrorRE = regexp.MustCompile(`\b(CUDA|Vulkan|Metal|SYCL|HIP|ROCm) error\b|GGML_ASSERT`)
	genericErrorRE = regexp.MustCompile(`(?i)\berror\b|\bfailed\b`)
)

const maxErrorLine = 200

// ErrorLine returns the line of llama.cpp's log that best explains a failure:
// the first backend error or assertion, else the first line mentioning an
// error or failure, cut to 200 characters. It returns "" when none matches.
func ErrorLine(log string) string {
	lines := strings.Split(log, "\n")
	for _, re := range []*regexp.Regexp{backendErrorRE, genericErrorRE} {
		for _, l := range lines {
			if l = strings.TrimSpace(l); re.MatchString(l) {
				if r := []rune(l); len(r) > maxErrorLine {
					return string(r[:maxErrorLine]) + "…"
				}
				return l
			}
		}
	}
	return ""
}

// lastLines returns the last n non-empty lines of s, indented for an error message.
func lastLines(s string, n int) string {
	var keep []string
	for _, l := range strings.Split(s, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			keep = append(keep, "  "+l)
		}
	}
	if len(keep) > n {
		keep = keep[len(keep)-n:]
	}
	return strings.Join(keep, "\n")
}
