// Package result builds, checks, scrubs and writes spec v0.1 result files.
// The Go types mirror the methodology repo's spec/v0.1/result.schema.json;
// CI validates files written by the tests against that schema.
package result

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/spec"
	"github.com/isometron/cli/internal/version"
)

// SchemaVersion is the result schema version this package writes.
const SchemaVersion = "0.1"

// Result is one benchmark run of one model on one machine.
type Result struct {
	SchemaVersion string        `json:"schema_version"`
	SpecVersion   string        `json:"spec_version"`
	CLIVersion    string        `json:"cli_version"`
	MeasuredAt    string        `json:"measured_at"`
	Hardware      Hardware      `json:"hardware"`
	Software      Software      `json:"software"`
	Model         Model         `json:"model"`
	Settings      *Settings     `json:"settings"`
	Results       []DepthResult `json:"results"`
	Flags         []string      `json:"flags"`
	Warnings      []string      `json:"warnings"`
	RawLog        string        `json:"raw_log"`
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

type Settings struct {
	GPULayersOffloaded int    `json:"gpu_layers_offloaded"`
	GPULayersTotal     int    `json:"gpu_layers_total"`
	FlashAttention     bool   `json:"flash_attention"`
	KVCacheTypeK       string `json:"kv_cache_type_k"`
	KVCacheTypeV       string `json:"kv_cache_type_v"`
	BatchSize          int    `json:"batch_size"`
	UBatchSize         int    `json:"ubatch_size"`
	Threads            int    `json:"threads"`
	SplitMode          string `json:"split_mode"`
}

// DepthResult is "ok" with PP and TG, or "did_not_fit"/"error" with Reason.
type DepthResult struct {
	Depth  int     `json:"depth"`
	Status string  `json:"status"`
	Reason string  `json:"reason,omitempty"`
	PP     *Metric `json:"pp,omitempty"`
	TG     *Metric `json:"tg,omitempty"`
}

type Metric struct {
	MedianTPS  float64   `json:"median_tps"`
	StddevTPS  float64   `json:"stddev_tps"`
	SamplesTPS []float64 `json:"samples_tps"`
}

// unknownBackend is recorded when no depth ran, so the backend was never observed.
const unknownBackend = "unknown"

// New assembles a result, applies the spec's checks, and replaces home with
// "~" in every free-text string. observed is nil when no depth ran.
func New(machine hw.Machine, model spec.Model, build bench.Build, observed *bench.Observed, results []bench.DepthResult, rawLog string, home string, now time.Time) Result {
	s := func(v string) string { return Scrub(v, home) }
	nullable := func(v string) *string {
		if v == "" {
			return nil
		}
		v = s(v)
		return &v
	}

	r := Result{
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
		Results: make([]DepthResult, 0, len(results)),
		RawLog:  s(rawLog),
	}
	for _, g := range machine.GPUs {
		r.Hardware.GPUs = append(r.Hardware.GPUs, GPU{Name: s(g.Name), MemoryBytes: g.MemoryBytes})
	}
	if observed != nil {
		r.Software.Runtime.Backend = observed.Backend
		r.Settings = &Settings{
			GPULayersOffloaded: observed.LayersOffloaded,
			GPULayersTotal:     observed.LayersTotal,
			FlashAttention:     observed.FlashAttention,
			KVCacheTypeK:       observed.TypeK,
			KVCacheTypeV:       observed.TypeV,
			BatchSize:          observed.Batch,
			UBatchSize:         observed.UBatch,
			Threads:            observed.Threads,
			SplitMode:          observed.SplitMode,
		}
	}
	for _, d := range results {
		out := DepthResult{Depth: d.Depth, Status: d.Status}
		if d.Status == "ok" {
			out.PP, out.TG = toMetric(d.PP), toMetric(d.TG)
		} else {
			out.Reason = s(d.Reason)
		}
		r.Results = append(r.Results, out)
	}
	r.Flags, r.Warnings = Checks(machine, observed, results)
	return r
}

func toMetric(m *bench.Metric) *Metric {
	if m == nil {
		return nil
	}
	return &Metric{MedianTPS: m.MedianTPS, StddevTPS: m.StddevTPS, SamplesTPS: m.SamplesTPS}
}

// Marshal encodes r as indented JSON without HTML escaping, so log text
// such as "<|im_start|>" stays readable.
func Marshal(r Result) ([]byte, error) {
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
	t, err := time.Parse(time.RFC3339, r.MeasuredAt)
	if err != nil {
		return "", fmt.Errorf("result has an invalid measured_at %q: %w", r.MeasuredAt, err)
	}
	b, err := Marshal(r)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	path := filepath.Join(outDir, t.UTC().Format("20060102-150405")+"_"+r.Model.ID+".json")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return "", err
	}
	return path, nil
}
