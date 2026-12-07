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

	"github.com/isometron/cli/internal/spec"
)

// PinnedBuild is the llama.cpp build used for flagship runs. It must match
// scripts/llama-cpp-version (a test checks this).
const PinnedBuild = "b13041"

const releasesURL = "https://github.com/ggml-org/llama.cpp/releases/tag/" + PinnedBuild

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
		return "", fmt.Errorf("llama-bench not found. Install llama.cpp build %s from %s, then put llama-bench on your PATH or pass --llama-bench PATH", PinnedBuild, releasesURL)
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
	help, _ := exec.Command(path, "--help").CombinedOutput()
	if !strings.Contains(string(help), "--n-depth") {
		return Build{}, fmt.Errorf("%s is too old: it has no -d/--n-depth option. Install llama.cpp build %s from %s", path, PinnedBuild, releasesURL)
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
type DepthResult struct {
	Depth  int
	Status string
	Reason string
	PP, TG *Metric
}

// RunModel runs llama-bench once per spec depth. observed is nil when no depth
// ran successfully. rawLog holds each command and its full stderr. err is only
// for failures that prevent running at all.
func RunModel(ctx context.Context, benchPath, modelPath string, maxContext int) (results []DepthResult, observed *Observed, rawLog string, err error) {
	var raw strings.Builder
	for _, depth := range spec.Depths {
		if depth+spec.PromptTokens+spec.GenTokens > maxContext {
			results = append(results, DepthResult{Depth: depth, Status: "did_not_fit", Reason: "exceeds model max context"})
			continue
		}
		args := spec.BenchArgs(modelPath, depth)
		fmt.Fprintf(&raw, "=== llama-bench %s\n", strings.Join(args, " "))

		var stdout, stderr bytes.Buffer
		cmd := exec.CommandContext(ctx, benchPath, args...)
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		runErr := cmd.Run()
		raw.Write(stderr.Bytes())

		var exitErr *exec.ExitError
		switch {
		case runErr != nil && !errors.As(runErr, &exitErr):
			return nil, nil, raw.String(), fmt.Errorf("running llama-bench: %w", runErr)
		case runErr != nil && IsOutOfMemory(stderr.String()):
			results = append(results, DepthResult{Depth: depth, Status: "did_not_fit", Reason: "out of memory"})
			continue
		case runErr != nil:
			results = append(results, DepthResult{Depth: depth, Status: "error", Reason: fmt.Sprintf("llama-bench exited with status %d", exitErr.ExitCode())})
			continue
		}

		pp, tg, settings, perr := ParseBenchJSON(stdout.Bytes())
		if perr != nil {
			results = append(results, DepthResult{Depth: depth, Status: "error", Reason: perr.Error()})
			continue
		}
		results = append(results, DepthResult{Depth: depth, Status: "ok", PP: &pp, TG: &tg})
		if observed == nil {
			fromLog := ParseLog(stderr.String())
			settings.LayersOffloaded, settings.LayersTotal = fromLog.LayersOffloaded, fromLog.LayersTotal
			settings.FlashAttention = fromLog.FlashAttention
			observed = &settings
		}
	}
	return results, observed, raw.String(), nil
}
