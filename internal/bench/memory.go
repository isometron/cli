package bench

// Memory lines read from llama-bench's verbose log, confirmed against
// llama.cpp v1.2.0 (b13368) on Metal (Apple M4) and CUDA (A100, RTX 5060 Ti);
// CPU-only machines were last checked on b13041 (the Pi run is still to do):
//
//	load_tensors:  MTL0_Mapped model buffer size =  2375.91 MiB              (one per buffer)
//	llama_context: constructing llama_context                                (starts each context)
//	llama_kv_cache: size =   72.00 MiB (   512 cells, …)                      (one per cache)
//	llama_memory_recurrent: size =  149.62 MiB (…)                            (hybrid models)
//	sched_reserve:       MTL0 compute buffer size =   317.27 MiB             (one per device)

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// Omitted log lines (spec v0.2 section 8): verbose debug output that no
// check uses, left out of the raw log and counted by name.
var omittedPrefixes = []struct{ prefix, name string }{
	{"llama_graph_n_input_tensors:", "llama_graph_n_input_tensors"},
	{"create_tensor:", "create_tensor"},
}

// TrimLog removes the omitted line types from log and counts them. The
// counts map always has every omitted name, 0 when none was seen.
func TrimLog(log string) (kept string, omitted map[string]int) {
	omitted = map[string]int{}
	for _, o := range omittedPrefixes {
		omitted[o.name] = 0
	}
	var b strings.Builder
	b.Grow(len(log) / 8)
	for len(log) > 0 {
		line := log
		if i := strings.IndexByte(log, '\n'); i >= 0 {
			line, log = log[:i+1], log[i+1:]
		} else {
			log = ""
		}
		dropped := false
		for _, o := range omittedPrefixes {
			if strings.HasPrefix(line, o.prefix) {
				omitted[o.name]++
				dropped = true
				break
			}
		}
		if !dropped {
			b.WriteString(line)
		}
	}
	return b.String(), omitted
}

// Memory is the memory llama.cpp reserved at one depth, in MiB, read from
// its log. A nil figure was not recorded (its line wasn't in the log);
// TotalMiB is set only when all three parts are.
type Memory struct {
	ModelMiB   *float64 // model buffers
	ContextMiB *float64 // context (KV) cache, and recurrent state, of the largest context
	WorkingMiB *float64 // compute buffers: the largest per device, added up
	TotalMiB   *float64
}

// Missing names the figures that were not recorded.
func (m Memory) Missing() []string {
	var out []string
	for _, f := range []struct {
		v    *float64
		name string
	}{{m.ModelMiB, "model"}, {m.ContextMiB, "context cache"}, {m.WorkingMiB, "working buffers"}} {
		if f.v == nil {
			out = append(out, f.name)
		}
	}
	return out
}

func (m Memory) String() string {
	f := func(p *float64) string {
		if p == nil {
			return "not recorded"
		}
		return strconv.FormatFloat(*p, 'f', 2, 64)
	}
	return fmt.Sprintf("model %s, context cache %s, working buffers %s, total %s MiB", f(m.ModelMiB), f(m.ContextMiB), f(m.WorkingMiB), f(m.TotalMiB))
}

var (
	modelBufferRe   = regexp.MustCompile(`^load_tensors:\s+\S+ model buffer size =\s+([0-9.]+) MiB`)
	contextStartRe  = regexp.MustCompile(`^llama_context: constructing llama_context`)
	cacheSizeRe     = regexp.MustCompile(`^(?:llama_kv_cache|llama_memory_recurrent): size =\s+([0-9.]+) MiB`)
	computeBufferRe = regexp.MustCompile(`^sched_reserve:\s+(\S+) compute buffer size =\s+([0-9.]+) MiB`)
)

// ParseMemory reads one depth's log (one llama-bench run):
//   - model: the model buffers of the first model load, added up;
//   - context cache: each context's caches added up (gpt-oss has two, hybrid
//     models a recurrent state too), keeping the largest context;
//   - working buffers: the largest compute buffer per device, added up.
func ParseMemory(depthLog string) Memory {
	var m Memory
	var model float64
	modelSeen, modelDone := false, false
	var contexts []float64 // cache total per context
	inContext := false
	working := map[string]float64{}
	for _, line := range strings.Split(depthLog, "\n") {
		if !modelDone {
			if g := modelBufferRe.FindStringSubmatch(line); g != nil {
				if v, ok := mib(g[1]); ok {
					model += v
					modelSeen = true
				}
				continue
			}
			if modelSeen && !strings.HasPrefix(line, "load_tensors:") {
				modelDone = true
			}
		}
		if contextStartRe.MatchString(line) {
			contexts = append(contexts, 0)
			inContext = true
			continue
		}
		if g := cacheSizeRe.FindStringSubmatch(line); g != nil {
			if v, ok := mib(g[1]); ok {
				if !inContext { // no context marker: each cache on its own
					contexts = append(contexts, 0)
				}
				contexts[len(contexts)-1] += v
			}
			continue
		}
		if g := computeBufferRe.FindStringSubmatch(line); g != nil {
			if v, ok := mib(g[2]); ok && v > working[g[1]] {
				working[g[1]] = v
			}
		}
	}
	if modelSeen {
		m.ModelMiB = &model
	}
	var ctx float64
	cacheSeen := false
	for _, c := range contexts {
		if c > 0 {
			cacheSeen = true
			ctx = max(ctx, c)
		}
	}
	if cacheSeen {
		m.ContextMiB = &ctx
	}
	if len(working) > 0 {
		var w float64
		for _, v := range working {
			w += v
		}
		m.WorkingMiB = &w
	}
	if m.ModelMiB != nil && m.ContextMiB != nil && m.WorkingMiB != nil {
		total := *m.ModelMiB + *m.ContextMiB + *m.WorkingMiB
		m.TotalMiB = &total
	}
	return m
}

func mib(s string) (float64, bool) {
	v, err := strconv.ParseFloat(s, 64)
	return v, err == nil && v >= 0
}
