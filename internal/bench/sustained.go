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
	DurationS float64 // how long it actually ran (also set when it failed)
	Samples   []SustainedSample
	// SustainedTPS is the median of the runs that ended in the last minute;
	// FirstMinuteTPS the median of those that ended in the first minute.
	SustainedTPS, FirstMinuteTPS float64
	// DropPct is how much slower the last minute was than the first, in
	// percent (negative when it got faster).
	DropPct  float64
	Observed *Observed // backend and settings from llama-bench's JSON
	// RawLog is the command and the first run's full output; later runs'
	// output is left out (spec v0.2 section 8), except a run that failed.
	RawLog string
	// RunsAfterFirstOmitted counts the later runs whose output was left out.
	RunsAfterFirstOmitted int
	// SensorsBefore and SensorsAfter are read by the caller around the test.
	SensorsBefore, SensorsAfter []sensors.Reading
}

const minute = 60.0

// SustainedProgress is told, about once a minute, how many whole minutes of
// the sustained test have passed and the median TG speed of the runs that
// ended in the last minute.
type SustainedProgress func(minutes int, tps float64)

// Sustained runs the sustained test: llama-bench with spec.SustainedArgs,
// back to back, until d has passed. threads caps llama.cpp's threads as in
// Options.Threads. progress (may be nil) is called after the first run to end
// in each new minute, except the last run. It stops at the first failed run (with llama.cpp's error;
// the result then holds only the raw log, which keeps that run's output) and
// when ctx ends (with ctx's error).
func Sustained(ctx context.Context, benchPath, modelPath string, d time.Duration, threads int, progress SustainedProgress) (SustainedResult, error) {
	args := spec.SustainedArgs(modelPath, threads)
	var raw strings.Builder
	fmt.Fprintf(&raw, "=== llama-bench %s (run back to back for %s)\n", strings.Join(args, " "), d)
	var s SustainedResult
	start := Now()
	reported := 0 // whole minutes already reported
	for {
		if err := ctx.Err(); err != nil {
			return SustainedResult{}, err
		}
		var stdout, stderr bytes.Buffer
		cmd := exec.CommandContext(ctx, benchPath, args...)
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		runErr := cmd.Run()
		if err := ctx.Err(); err != nil {
			return SustainedResult{}, err
		}
		tps, obs, parseErr := 0.0, Observed{}, error(nil)
		if runErr == nil {
			tps, obs, parseErr = parseSustainedJSON(stdout.Bytes())
		}
		// The first run's output is kept in full; a later run's only when it
		// failed, so errors stay visible. The others are counted.
		if len(s.Samples) == 0 || runErr != nil || parseErr != nil {
			raw.Write(stderr.Bytes())
		} else {
			s.RunsAfterFirstOmitted++
		}
		// A failed test returns how long it ran (DurationS) and its raw log;
		// the error is the reason, without a "sustained test" prefix.
		failed := func(err error) (SustainedResult, error) {
			return SustainedResult{DurationS: Now().Sub(start).Seconds(), RawLog: raw.String(), RunsAfterFirstOmitted: s.RunsAfterFirstOmitted}, err
		}
		var exitErr *exec.ExitError
		switch {
		case runErr != nil && errors.As(runErr, &exitErr):
			return failed(errors.New(failureReason(exitErr, stderr.String())))
		case runErr != nil:
			return failed(fmt.Errorf("running llama-bench: %w", runErr))
		case parseErr != nil:
			return failed(parseErr)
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
		if minutes := int(elapsed / time.Minute); progress != nil && minutes > reported {
			reported = minutes
			progress(minutes, Median(lastMinute(s.Samples, elapsed.Seconds())))
		}
	}
	var first []float64
	for _, x := range s.Samples {
		if x.OffsetS <= minute {
			first = append(first, x.TPS)
		}
	}
	last := lastMinute(s.Samples, s.DurationS)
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

// lastMinute returns the speeds of the runs that ended in the minute before
// the offset at (in seconds).
func lastMinute(samples []SustainedSample, at float64) []float64 {
	var tps []float64
	for _, x := range samples {
		if x.OffsetS > at-minute {
			tps = append(tps, x.TPS)
		}
	}
	return tps
}

// parseSustainedJSON reads the TG speed of one sustained-test run (one repeat).
func parseSustainedJSON(stdout []byte) (float64, Observed, error) {
	var entries []benchEntry
	if err := json.Unmarshal(stdout, &entries); err != nil {
		return 0, Observed{}, fmt.Errorf("unreadable llama-bench output: %w", err)
	}
	for _, e := range entries {
		if e.NPrompt == 0 && e.NGen == spec.GenTokens && len(e.SamplesTS) > 0 {
			// The sustained test runs without -v, so the log can't say how
			// many layers were offloaded or whether flash attention was on.
			return e.SamplesTS[len(e.SamplesTS)-1], Observed{
				Backend: normalizeBackend(e.Backends), TypeK: e.TypeK, TypeV: e.TypeV,
				Batch: e.NBatch, UBatch: e.NUBatch, Threads: e.NThreads, SplitMode: e.SplitMode,
				LayersUnknown: true, FlashAttentionUnknown: true,
			}, nil
		}
	}
	return 0, Observed{}, fmt.Errorf("llama-bench output is missing the TG result")
}
