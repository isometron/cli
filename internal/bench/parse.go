package bench

// Log lines this package relies on, confirmed with `-v` against llama.cpp
// v1.2.0 (b13368) on Metal (Apple M4) and CUDA (A100, RTX 5060 Ti):
//
//	load_tensors: offloaded 37/37 layers to GPU
//	llama_context: flash_attn            = enabled
//	error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)   (Metal OOM)
//	llama_bench: error: failed to run depth                                             (exit status 1)
//
// Threads, KV-cache types, batch sizes, split mode and backend come from the
// JSON output, which reports them correctly. n_gpu_layers and flash_attn in
// the JSON are the requested values, so the actual ones come from the log.

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/isometron/cli/internal/spec"
)

// Metric is one measured speed in tokens per second: every repeat in
// SamplesTPS, and the median and sample standard deviation of the repeats
// after the warm-up (spec v0.2 section 4: repeats 3-7 of 7).
type Metric struct {
	MedianTPS  float64
	StddevTPS  float64
	SamplesTPS []float64
}

// Observed are the settings the runtime actually used. LayersUnknown and
// FlashAttentionUnknown are set when the log had no line for them (a
// changed llama.cpp): those settings are then not recorded.
type Observed struct {
	Backend                      string
	LayersOffloaded, LayersTotal int
	LayersUnknown                bool
	FlashAttention               bool
	FlashAttentionUnknown        bool
	TypeK, TypeV                 string
	Batch, UBatch, Threads       int
	SplitMode                    string
}

type benchEntry struct {
	NPrompt   int       `json:"n_prompt"`
	NGen      int       `json:"n_gen"`
	Backends  string    `json:"backends"`
	NBatch    int       `json:"n_batch"`
	NUBatch   int       `json:"n_ubatch"`
	NThreads  int       `json:"n_threads"`
	TypeK     string    `json:"type_k"`
	TypeV     string    `json:"type_v"`
	SplitMode string    `json:"split_mode"`
	SamplesTS []float64 `json:"samples_ts"`
}

// ParseBenchJSON reads llama-bench's JSON output for one depth: the PP entry
// (n_prompt 512, n_gen 0), the TG entry (n_prompt 0, n_gen 128), and the
// settings it reports.
func ParseBenchJSON(stdout []byte) (pp, tg Metric, settings Observed, err error) {
	var entries []benchEntry
	if err := json.Unmarshal(stdout, &entries); err != nil {
		return Metric{}, Metric{}, Observed{}, fmt.Errorf("unreadable llama-bench output: %w", err)
	}
	var havePP, haveTG bool
	for _, e := range entries {
		switch {
		case e.NPrompt == spec.PromptTokens && e.NGen == 0:
			if len(e.SamplesTS) != spec.Repetitions {
				return Metric{}, Metric{}, Observed{}, sampleCountError("prompt processing", len(e.SamplesTS))
			}
			pp, havePP = metric(e.SamplesTS), true
		case e.NPrompt == 0 && e.NGen == spec.GenTokens:
			if len(e.SamplesTS) != spec.Repetitions {
				return Metric{}, Metric{}, Observed{}, sampleCountError("generation", len(e.SamplesTS))
			}
			tg, haveTG = metric(e.SamplesTS), true
		default:
			continue
		}
		settings = Observed{
			Backend: normalizeBackend(e.Backends), TypeK: e.TypeK, TypeV: e.TypeV,
			Batch: e.NBatch, UBatch: e.NUBatch, Threads: e.NThreads, SplitMode: e.SplitMode,
		}
	}
	if !havePP || !haveTG {
		return Metric{}, Metric{}, Observed{}, fmt.Errorf("llama-bench output is missing the PP or TG result")
	}
	return pp, tg, settings, nil
}

func metric(samples []float64) Metric { return NewMetric(samples) }

// NewMetric keeps every sample and computes the median and standard
// deviation over Kept(samples).
func NewMetric(samples []float64) Metric {
	kept := Kept(samples)
	return Metric{MedianTPS: Median(kept), StddevTPS: SampleStddev(kept), SamplesTPS: samples}
}

// KeptFrom is the first repeat (counting from 1) that counts towards the
// median and standard deviation.
const KeptFrom = spec.WarmupRepeats + 1

// Kept returns the repeats after the warm-up. A run with no more repeats than
// the warm-up (not the standard -r 7) keeps them all rather than none.
func Kept(samples []float64) []float64 {
	if len(samples) <= spec.WarmupRepeats {
		return samples
	}
	return samples[spec.WarmupRepeats:]
}

// normalizeBackend turns llama-bench's backend list (e.g. "MTL,BLAS") into
// one name: CUDA, Metal, ROCm, Vulkan, SYCL or CPU.
func normalizeBackend(backends string) string {
	b := strings.ToUpper(backends)
	switch {
	case strings.Contains(b, "CUDA"):
		return "CUDA"
	case strings.Contains(b, "MTL"), strings.Contains(b, "METAL"):
		return "Metal"
	case strings.Contains(b, "ROCM"), strings.Contains(b, "HIP"):
		return "ROCm"
	case strings.Contains(b, "VULKAN"):
		return "Vulkan"
	case strings.Contains(b, "SYCL"):
		return "SYCL"
	default:
		return "CPU"
	}
}

var (
	offloadedRe = regexp.MustCompile(`offloaded (\d+)/(\d+) layers to GPU`)
	flashAttnRe = regexp.MustCompile(`flash_attn\s*=\s*(\w+)`)
	// A build that resolves "auto" says what it chose.
	flashAttnResolvedRe = regexp.MustCompile(`Flash Attention was auto, set to (\w+)`)
)

// sampleCountError: llama-bench didn't return the spec's repetitions, so the
// depth is an error rather than a median of the wrong number of runs.
func sampleCountError(what string, n int) error {
	return fmt.Errorf("llama-bench returned %d %s results, expected %d", n, what, spec.Repetitions)
}

// ParseLog reads the layers actually offloaded and whether flash attention
// was actually enabled from llama-bench's verbose log.
func ParseLog(stderr string) Observed {
	o := Observed{LayersUnknown: true, FlashAttentionUnknown: true}
	if m := offloadedRe.FindStringSubmatch(stderr); m != nil {
		o.LayersOffloaded, _ = strconv.Atoi(m[1])
		o.LayersTotal, _ = strconv.Atoi(m[2])
		o.LayersUnknown = false
	}
	value := ""
	if m := flashAttnResolvedRe.FindStringSubmatch(stderr); m != nil {
		value = m[1]
	} else if m := flashAttnRe.FindStringSubmatch(stderr); m != nil {
		value = m[1]
	}
	// Only a value we recognise is recorded; anything else (such as "auto")
	// stays unknown, so the file says "not recorded" rather than a wrong "off".
	switch strings.ToLower(value) {
	case "enabled", "on", "1", "true":
		o.FlashAttention, o.FlashAttentionUnknown = true, false
	case "disabled", "off", "0", "false":
		o.FlashAttention, o.FlashAttentionUnknown = false, false
	}
	return o
}

var oomMarkers = []string{
	"out of memory",
	"outofmemory",
	"insufficient memory",
	"failed to allocate",
	"unable to allocate",
	"erroroutofdevicememory",
}

// oomTailLines is how much of the end of a failed run's log is searched for an
// out-of-memory message. The error that ended the run is near the end (in a
// real Metal log, 12 lines from it); earlier allocation warnings can be
// harmless, since llama.cpp falls back and carries on.
const oomTailLines = 40

// fatalCudaOOM are CUDA's own allocation failures. They end the run, so they
// count anywhere in the log: a debugger backtrace after them can push them far
// beyond the last oomTailLines lines.
var fatalCudaOOM = []string{
	"cuda error: out of memory",
	"cudamalloc failed: out of memory",
}

// IsOutOfMemory reports whether a failed run's log ends with an out-of-memory
// error (Metal, CUDA, Vulkan or a failed allocation), or contains one of
// CUDA's fatal allocation failures anywhere.
func IsOutOfMemory(stderr string) bool {
	all := strings.ToLower(stderr)
	for _, m := range fatalCudaOOM {
		if strings.Contains(all, m) {
			return true
		}
	}
	s := strings.ToLower(tail(stderr, oomTailLines))
	for _, m := range oomMarkers {
		if strings.Contains(s, m) {
			return true
		}
	}
	return false
}

// tail returns the last n non-empty lines of s.
func tail(s string, n int) string {
	var keep []string
	for _, l := range strings.Split(s, "\n") {
		if strings.TrimSpace(l) != "" {
			keep = append(keep, l)
		}
	}
	if len(keep) > n {
		keep = keep[len(keep)-n:]
	}
	return strings.Join(keep, "\n")
}
