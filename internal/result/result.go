// Package result builds, checks, scrubs and writes spec v0.2 result files.
// The Go types mirror the methodology repo's spec/v0.2/result.schema.json
// (copied into testdata); the tests and CI validate files written by the
// tests against it.
package result

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/sensors"
	"github.com/isometron/cli/internal/spec"
	"github.com/isometron/cli/internal/version"
)

// SchemaVersion is the result schema version this package writes.
const SchemaVersion = "0.2"

// Result is one benchmark run of one model on one machine.
type Result struct {
	SchemaVersion string        `json:"schema_version"`
	SpecVersion   string        `json:"spec_version"`
	CLIVersion    string        `json:"cli_version"`
	MeasuredAt    string        `json:"measured_at"`
	Kind          string        `json:"kind"`
	Hardware      Hardware      `json:"hardware"`
	Software      Software      `json:"software"`
	Model         Model         `json:"model"`
	Settings      *Settings     `json:"settings"`
	Results       []DepthResult `json:"results"`
	Flags         []string      `json:"flags"`
	Warnings      []string      `json:"warnings"`
	RawLog        string        `json:"raw_log"`
	// LogOmitted counts the verbose debug lines left out of RawLog, by name.
	LogOmitted map[string]int `json:"log_omitted"`
}

type Hardware struct {
	OSFamily  string  `json:"os_family"`
	CPU       string  `json:"cpu"`
	RAMBytes  int64   `json:"ram_bytes"`
	AppleChip *string `json:"apple_chip"`
	Board     *string `json:"board"`
	GPUs      []GPU   `json:"gpus"`
}

type GPU struct {
	Name        string `json:"name"`
	MemoryBytes int64  `json:"memory_bytes"`
}

type Software struct {
	OS          string  `json:"os"`
	OSVersion   string  `json:"os_version"`
	Kernel      *string `json:"kernel"`
	GPUDriver   *string `json:"gpu_driver"`
	CUDAVersion *string `json:"cuda_version"`
	Runtime     Runtime `json:"runtime"`
}

type Runtime struct {
	Name        string `json:"name"`
	Version     string `json:"version"`
	BuildNumber int    `json:"build_number"`
	BuildCommit string `json:"build_commit"`
	Backend     string `json:"backend"`
}

type Model struct {
	ID           string `json:"id"`
	Repository   string `json:"repository"`
	Revision     string `json:"revision"`
	File         string `json:"file"`
	SHA256       string `json:"sha256"`
	Format       string `json:"format"`
	Quantization string `json:"quantization"`
}

// Settings the runtime actually used. A null setting was not recorded: its
// line wasn't in llama.cpp's log.
type Settings struct {
	GPULayersOffloaded *int   `json:"gpu_layers_offloaded"`
	GPULayersTotal     *int   `json:"gpu_layers_total"`
	FlashAttention     *bool  `json:"flash_attention"`
	KVCacheTypeK       string `json:"kv_cache_type_k"`
	KVCacheTypeV       string `json:"kv_cache_type_v"`
	BatchSize          int    `json:"batch_size"`
	UBatchSize         int    `json:"ubatch_size"`
	Threads            int    `json:"threads"`
	SplitMode          string `json:"split_mode"`
}

// DepthResult is "ok" with PP and TG, or "did_not_fit"/"error" with Reason.
// SensorsBefore and SensorsAfter are null when no reading was available
// (or the depth never ran).
type DepthResult struct {
	Depth         int       `json:"depth"`
	Status        string    `json:"status"`
	Reason        string    `json:"reason,omitempty"`
	PP            *Metric   `json:"pp,omitempty"`
	TG            *Metric   `json:"tg,omitempty"`
	SensorsBefore []Reading `json:"sensors_before"`
	SensorsAfter  []Reading `json:"sensors_after"`
	Memory        *Memory   `json:"memory"`
	// Predicted is set on every "did_not_fit": true when the depth wasn't
	// attempted because NeedMiB (the published memory needed, spec section
	// 6) plus the 10% margin is more than UsableMiB, false when it was
	// attempted and failed.
	Predicted *bool  `json:"predicted,omitempty"`
	NeedMiB   *int64 `json:"need_mib,omitempty"`
	UsableMiB *int64 `json:"usable_mib,omitempty"`
}

// Memory is what llama.cpp reserved at one depth, in MiB, read from its log;
// a null figure was not recorded. Null as a whole when the depth never ran.
type Memory struct {
	ModelMiB          *float64 `json:"model_mib"`
	ContextCacheMiB   *float64 `json:"context_cache_mib"`
	WorkingBuffersMiB *float64 `json:"working_buffers_mib"`
	TotalMiB          *float64 `json:"total_mib"`
}

func toMemory(m *bench.Memory) *Memory {
	if m == nil {
		return nil
	}
	r := func(p *float64) *float64 { // to 0.01 MiB, as llama.cpp prints them
		if p == nil {
			return nil
		}
		v := math.Round(*p*100) / 100
		return &v
	}
	return &Memory{ModelMiB: r(m.ModelMiB), ContextCacheMiB: r(m.ContextMiB), WorkingBuffersMiB: r(m.WorkingMiB), TotalMiB: r(m.TotalMiB)}
}

// Metric is one measurement: every repeat in SamplesTPS, and the median and
// standard deviation of the repeats from KeptFrom on (counting from 1).
type Metric struct {
	MedianTPS  float64   `json:"median_tps"`
	StddevTPS  float64   `json:"stddev_tps"`
	SamplesTPS []float64 `json:"samples_tps"`
	KeptFrom   int       `json:"kept_from"`
	Notes      []string  `json:"notes"`
}

// Reading is one power, temperature or throttle reading, with its scope.
type Reading struct {
	Device string  `json:"device,omitempty"`
	Name   string  `json:"name"`
	Value  float64 `json:"value"`
	Unit   string  `json:"unit"`
	Scope  string  `json:"scope"`
}

// toReadings converts sensor readings; none (or not read) gives nil, which
// is written as null: "not available".
func toReadings(rs []sensors.Reading) []Reading {
	if len(rs) == 0 {
		return nil
	}
	out := make([]Reading, 0, len(rs))
	for _, r := range rs {
		out = append(out, Reading{Device: r.Device, Name: r.Name, Value: r.Value, Unit: r.Unit, Scope: r.Scope})
	}
	return out
}

// unknownBackend is recorded when no depth ran, so the backend was never observed.
const unknownBackend = "unknown"

// New assembles a result, applies the spec's checks, and scrubs personal
// details (see Scrubber) from every free-text string. observed is nil when no
// depth ran.
func New(machine hw.Machine, model spec.Model, build bench.Build, observed *bench.Observed, results []bench.DepthResult, rawLog string, sc Scrubber, now time.Time) Result {
	s := sc.Scrub
	h := newHeader(machine, model, build, sc, now)
	kept, omitted := bench.TrimLog(rawLog)
	r := Result{
		SchemaVersion: h.SchemaVersion,
		SpecVersion:   h.SpecVersion,
		CLIVersion:    h.CLIVersion,
		MeasuredAt:    h.MeasuredAt,
		Kind:          KindModel,
		Hardware:      h.Hardware,
		Software:      h.Software,
		Model:         h.Model,
		Results:       make([]DepthResult, 0, len(results)),
		RawLog:        s(kept),
		LogOmitted:    omitted,
	}
	if observed != nil {
		r.Software.Runtime.Backend = observed.Backend
		r.Settings = &Settings{
			KVCacheTypeK: observed.TypeK,
			KVCacheTypeV: observed.TypeV,
			BatchSize:    observed.Batch,
			UBatchSize:   observed.UBatch,
			Threads:      observed.Threads,
			SplitMode:    observed.SplitMode,
		}
		if !observed.LayersUnknown {
			r.Settings.GPULayersOffloaded, r.Settings.GPULayersTotal = &observed.LayersOffloaded, &observed.LayersTotal
		}
		if !observed.FlashAttentionUnknown {
			r.Settings.FlashAttention = &observed.FlashAttention
		}
	}
	for _, d := range results {
		out := DepthResult{Depth: d.Depth, Status: d.Status, SensorsBefore: toReadings(d.SensorsBefore), SensorsAfter: toReadings(d.SensorsAfter), Memory: toMemory(d.Memory)}
		if d.Status == "ok" {
			out.PP, out.TG = toMetric(d.PP), toMetric(d.TG)
		} else {
			out.Reason = s(d.Reason)
		}
		if d.Status == "did_not_fit" {
			predicted := d.Predicted
			out.Predicted = &predicted
			if predicted {
				need, usable := d.NeedMiB, d.UsableMiB
				out.NeedMiB, out.UsableMiB = &need, &usable
			}
		}
		r.Results = append(r.Results, out)
	}
	r.Flags, r.Warnings = Checks(machine, observed, results)
	return r
}

// header is what every result file starts with: the run, hardware, software
// and model blocks.
type header struct {
	SchemaVersion, SpecVersion, CLIVersion, MeasuredAt string
	Hardware                                           Hardware
	Software                                           Software
	Model                                              Model
}

func newHeader(machine hw.Machine, model spec.Model, build bench.Build, sc Scrubber, now time.Time) header {
	s := sc.Scrub
	nullable := func(v string) *string {
		if v == "" {
			return nil
		}
		v = s(v)
		return &v
	}

	r := header{
		SchemaVersion: SchemaVersion,
		SpecVersion:   spec.Version,
		CLIVersion:    version.Version,
		MeasuredAt:    now.UTC().Format(time.RFC3339),
		Hardware: Hardware{
			OSFamily:  machine.OSFamily,
			CPU:       s(machine.CPU),
			RAMBytes:  machine.RAMBytes,
			AppleChip: nullable(machine.AppleChip),
			Board:     nullable(machine.Board),
			GPUs:      []GPU{},
		},
		Software: Software{
			OS:          s(machine.OS),
			OSVersion:   s(machine.OSVersion),
			Kernel:      nullable(machine.Kernel),
			GPUDriver:   nullable(machine.GPUDriver),
			CUDAVersion: nullable(machine.CUDAVersion),
			Runtime: Runtime{
				Name:        "llama.cpp",
				Version:     build.Version,
				BuildNumber: build.Number,
				BuildCommit: build.Commit,
				Backend:     unknownBackend,
			},
		},
		Model: Model{
			ID:           model.ID,
			Repository:   model.GGUF.Repository,
			Revision:     model.GGUF.Revision,
			File:         s(model.GGUF.File),
			SHA256:       model.GGUF.SHA256,
			Format:       "gguf",
			Quantization: model.GGUF.Quantization,
		},
	}
	for _, g := range machine.GPUs {
		r.Hardware.GPUs = append(r.Hardware.GPUs, GPU{Name: s(g.Name), MemoryBytes: g.MemoryBytes})
	}
	return r
}

func toMetric(m *bench.Metric) *Metric {
	if m == nil {
		return nil
	}
	// ParseBenchJSON accepts only the standard spec.Repetitions samples, so
	// the warm-up repeats are always left out: kept_from is always KeptFrom.
	return &Metric{MedianTPS: m.MedianTPS, StddevTPS: m.StddevTPS, SamplesTPS: m.SamplesTPS, KeptFrom: bench.KeptFrom, Notes: MetricNotes(m)}
}

// Marshal encodes r as indented JSON without HTML escaping, so log text
// such as "<|im_start|>" stays readable.
func Marshal(r any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Write saves r in outDir (created if needed) as YYYYMMDD-HHMMSS_<model-id>.json,
// using the UTC time the run started, and returns the file's path.
func Write(r Result, outDir string) (string, error) {
	return write(r, r.MeasuredAt, r.Model.ID, outDir)
}

// WriteSustained saves r in outDir as YYYYMMDD-HHMMSS_sustained.json.
func WriteSustained(r SustainedFile, outDir string) (string, error) {
	return write(r, r.MeasuredAt, KindSustained, outDir)
}

func write(r any, measuredAt, suffix, outDir string) (string, error) {
	t, err := time.Parse(time.RFC3339, measuredAt)
	if err != nil {
		return "", fmt.Errorf("result has an invalid measured_at %q: %w", measuredAt, err)
	}
	b, err := Marshal(r)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	path := filepath.Join(outDir, t.UTC().Format("20060102-150405")+"_"+suffix+".json")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// SustainedRunsOmitted is the log_omitted key, in sustained files only, that
// counts the runs after the first whose output was left out of raw_log.
const SustainedRunsOmitted = "sustained_runs_after_first"

// File kinds: one model's run, or the sustained test (spec v0.2 section 5).
const (
	KindModel     = "model"
	KindSustained = "sustained"
)

// SustainedFile is the sustained test's result file: the same run, hardware,
// software and model blocks as a model's result, and the sustained speed.
type SustainedFile struct {
	SchemaVersion string         `json:"schema_version"`
	SpecVersion   string         `json:"spec_version"`
	CLIVersion    string         `json:"cli_version"`
	MeasuredAt    string         `json:"measured_at"`
	Kind          string         `json:"kind"`
	Hardware      Hardware       `json:"hardware"`
	Software      Software       `json:"software"`
	Model         Model          `json:"model"`
	Sustained     SustainedData  `json:"sustained"`
	Flags         []string       `json:"flags"`
	Warnings      []string       `json:"warnings"`
	RawLog        string         `json:"raw_log"`
	LogOmitted    map[string]int `json:"log_omitted"`
}

// SustainedData is the sustained test's outcome. DropPct is how much slower
// the last minute was than the first, in percent (negative if faster).
type SustainedData struct {
	DurationS      float64           `json:"duration_s"`
	SustainedTPS   float64           `json:"sustained_tps"`
	FirstMinuteTPS float64           `json:"first_minute_tps"`
	DropPct        float64           `json:"drop_pct"`
	Samples        []SustainedSample `json:"samples"`
	SensorsBefore  []Reading         `json:"sensors_before"`
	SensorsAfter   []Reading         `json:"sensors_after"`
}

// SustainedSample is one run's TG speed and when it ended (seconds from the start).
type SustainedSample struct {
	OffsetS float64 `json:"offset_s"`
	TPS     float64 `json:"tps"`
}

// NewSustained assembles the sustained test's result file, scrubbed like New.
func NewSustained(machine hw.Machine, model spec.Model, build bench.Build, st bench.SustainedResult, sc Scrubber, now time.Time) SustainedFile {
	h := newHeader(machine, model, build, sc, now)
	r := SustainedFile{
		SchemaVersion: h.SchemaVersion,
		SpecVersion:   h.SpecVersion,
		CLIVersion:    h.CLIVersion,
		MeasuredAt:    h.MeasuredAt,
		Kind:          KindSustained,
		Hardware:      h.Hardware,
		Software:      h.Software,
		Model:         h.Model,
		Sustained: SustainedData{
			DurationS:      st.DurationS,
			SustainedTPS:   st.SustainedTPS,
			FirstMinuteTPS: st.FirstMinuteTPS,
			DropPct:        st.DropPct,
			Samples:        make([]SustainedSample, 0, len(st.Samples)),
			SensorsBefore:  toReadings(st.SensorsBefore),
			SensorsAfter:   toReadings(st.SensorsAfter),
		},
	}
	kept, omitted := bench.TrimLog(st.RawLog)
	// Only the first run's output is in the log (spec v0.2 section 8).
	omitted[SustainedRunsOmitted] = st.RunsAfterFirstOmitted
	r.RawLog, r.LogOmitted = sc.Scrub(kept), omitted
	for _, x := range st.Samples {
		r.Sustained.Samples = append(r.Sustained.Samples, SustainedSample{OffsetS: x.OffsetS, TPS: x.TPS})
	}
	if st.Observed != nil {
		r.Software.Runtime.Backend = st.Observed.Backend
	}
	// Only the backend is known without -v, so cpu_fallback here means the
	// CPU backend on a machine with a GPU.
	r.Flags, r.Warnings = Checks(machine, st.Observed, nil)
	return r
}
