package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"

	"github.com/isometron/cli/internal/sensors"
	"github.com/isometron/cli/internal/spec"
)

// SustainedDuration is how long the sustained test runs (spec v0.2 section 5).
// A variable so tests can shorten it.
var SustainedDuration = 10 * time.Minute

// Now is the clock the sustained test reads; tests replace it.
var Now = time.Now

// SustainedSample is one run's TG speed and when it ended, in seconds from
// the start of the test.
type SustainedSample struct {
	OffsetS float64
	TPS     float64
}

// SustainedResult is the outcome of the sustained test.
type SustainedResult struct {
	DurationS float64 // how long it actually ran
	Samples   []SustainedSample
	// SustainedTPS is the median of the runs that ended in the last minute;
	// FirstMinuteTPS the median of those that ended in the first minute.
	SustainedTPS, FirstMinuteTPS float64
	// DropPct is how much slower the last minute was than the first, in
	// percent (negative when it got faster).
	DropPct  float64
	Observed *Observed // backend and settings from llama-bench's JSON
	RawLog   string
	// SensorsBefore and SensorsAfter are read by the caller around the test.
	SensorsBefore, SensorsAfter []sensors.Reading
}

const minute = 60.0

// Sustained runs the sustained test: llama-bench with spec.SustainedArgs,
// back to back, until d has passed. It stops at the first failed run (with
// llama.cpp's error) and when ctx ends (with ctx's error).
func Sustained(ctx context.Context, benchPath, modelPath string, d time.Duration) (SustainedResult, error) {
	args := spec.SustainedArgs(modelPath)
	var raw strings.Builder
	fmt.Fprintf(&raw, "=== llama-bench %s (run back to back for %s)\n", strings.Join(args, " "), d)
	var s SustainedResult
	start := Now()
	for {
		if err := ctx.Err(); err != nil {
			return SustainedResult{}, err
		}
		var stdout, stderr bytes.Buffer
		cmd := exec.CommandContext(ctx, benchPath, args...)
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		runErr := cmd.Run()
		raw.Write(stderr.Bytes())
		if err := ctx.Err(); err != nil {
			return SustainedResult{}, err
		}
		var exitErr *exec.ExitError
		switch {
		case runErr != nil && errors.As(runErr, &exitErr):
			return SustainedResult{}, fmt.Errorf("sustained test: %s", failureReason(exitErr, stderr.String()))
		case runErr != nil:
			return SustainedResult{}, fmt.Errorf("running llama-bench: %w", runErr)
		}
		tps, obs, err := parseSustainedJSON(stdout.Bytes())
		if err != nil {
			return SustainedResult{}, fmt.Errorf("sustained test: %w", err)
		}
		if s.Observed == nil {
			s.Observed = &obs
		}
		elapsed := Now().Sub(start)
		s.Samples = append(s.Samples, SustainedSample{OffsetS: elapsed.Seconds(), TPS: tps})
		if elapsed >= d {
			s.DurationS = elapsed.Seconds()
			break
		}
	}
	var first, last []float64
	for _, x := range s.Samples {
		if x.OffsetS <= minute {
			first = append(first, x.TPS)
		}
		if x.OffsetS > s.DurationS-minute {
			last = append(last, x.TPS)
		}
	}
	if len(first) == 0 { // a first run longer than a minute
		first = []float64{s.Samples[0].TPS}
	}
	s.SustainedTPS, s.FirstMinuteTPS = Median(last), Median(first)
	if s.FirstMinuteTPS > 0 {
		s.DropPct = (s.FirstMinuteTPS - s.SustainedTPS) / s.FirstMinuteTPS * 100
	}
	s.RawLog = raw.String()
	return s, nil
}

// parseSustainedJSON reads the TG speed of one sustained-test run (one repeat).
func parseSustainedJSON(stdout []byte) (float64, Observed, error) {
	var entries []benchEntry
	if err := json.Unmarshal(stdout, &entries); err != nil {
		return 0, Observed{}, fmt.Errorf("unreadable llama-bench output: %w", err)
	}
	for _, e := range entries {
		if e.NPrompt == 0 && e.NGen == spec.GenTokens && len(e.SamplesTS) > 0 {
			return e.SamplesTS[len(e.SamplesTS)-1], Observed{
				Backend: normalizeBackend(e.Backends), TypeK: e.TypeK, TypeV: e.TypeV,
				Batch: e.NBatch, UBatch: e.NUBatch, Threads: e.NThreads, SplitMode: e.SplitMode,
			}, nil
		}
	}
	return 0, Observed{}, fmt.Errorf("llama-bench output is missing the TG result")
}
