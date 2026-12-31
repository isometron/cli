package bench

import (
	"compress/gzip"
	"io"
	"math"
	"os"
	"strings"
	"testing"
)

// macLog is the raw log of a real v0.1 run: qwen3-4b on an M4 MacBook Air
// (Metal), llama.cpp b13041, all three depths, home folder already "~".
func macLog(t *testing.T) string {
	t.Helper()
	f, err := os.Open("testdata/mac-qwen3-4b-b13041.log.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	z, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	b, err := io.ReadAll(z)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// depthLog cuts one depth's part (from its "=== llama-bench" line) out of a raw log.
func depthLog(t *testing.T, log string, n int) string {
	t.Helper()
	parts := strings.Split(log, "=== llama-bench ")
	if len(parts) <= n+1 {
		t.Fatalf("log has %d depths", len(parts)-1)
	}
	return "=== llama-bench " + parts[n+1]
}

// Spec v0.2 section 8: two verbose debug line types are left out of the raw
// log and counted; everything the checks read stays.
func TestTrimLogCountsOmitted(t *testing.T) {
	log := macLog(t)
	kept, omitted := TrimLog(log)
	if omitted["llama_graph_n_input_tensors"] != 6696 || omitted["create_tensor"] != 1857 || len(omitted) != 2 {
		t.Errorf("omitted = %v, want 6696 graph lines and 1857 tensor lines", omitted)
	}
	if strings.Contains(kept, "llama_graph_n_input_tensors:") || strings.Contains(kept, "\ncreate_tensor:") {
		t.Error("kept log still has omitted lines")
	}
	if n := strings.Count(kept, "load_tensors: offloaded 37/37 layers to GPU"); n != 3 {
		t.Errorf("kept log has %d offload lines, want 3", n)
	}
	if n := strings.Count(kept, "flash_attn            = enabled"); n != 6 {
		t.Errorf("kept log has %d flash-attention lines, want 6", n)
	}
	if o := ParseLog(kept); o.LayersOffloaded != 37 || !o.FlashAttention {
		t.Errorf("settings from the kept log = %+v", o)
	}
	if len(kept) > 120_000 || len(log) < 1_200_000 {
		t.Errorf("log %d bytes, kept %d, want ~1.27 MB down to under 120 KB", len(log), len(kept))
	}
	if _, omitted := TrimLog(""); omitted["create_tensor"] != 0 || len(omitted) != 2 {
		t.Errorf("empty log: omitted = %v, want both counts at 0", omitted)
	}
}

func near(p *float64, want float64) bool { return p != nil && math.Abs(*p-want) < 0.01 }

// Spec v0.2 section 8 / decisions 11: qwen3-4b on the Mac reserves 2,680 MiB
// for the model, 72 MiB of context cache and ~340 MiB of working buffers at
// depth 0 (the cache grows to 1,224 and 4,680 MiB at 8K and 32K).
func TestParseMemoryQwen4BMac(t *testing.T) {
	log := macLog(t)
	m := ParseMemory(depthLog(t, log, 0))
	if !near(m.ModelMiB, 304.28+2375.91) || !near(m.ContextMiB, 72) || !near(m.WorkingMiB, 317.27+20.52) || !near(m.TotalMiB, 2680.19+72+337.79) {
		t.Errorf("depth 0 memory = %s", m)
	}
	if len(m.Missing()) != 0 {
		t.Errorf("missing = %v", m.Missing())
	}
	for n, ctx := range map[int]float64{1: 1224, 2: 4680} {
		if m := ParseMemory(depthLog(t, log, n)); !near(m.ContextMiB, ctx) {
			t.Errorf("depth %d context cache = %s, want %v (the largest context)", n, m, ctx)
		}
	}
}

// gpt-oss (sliding-window attention) has two caches per context, and hybrid
// models (Qwen3.8) a recurrent state: each context's caches are added up,
// and the largest context counts. Two GPUs' working buffers are added up.
func TestParseMemoryCachesPerContext(t *testing.T) {
	log := `load_tensors: offloaded 66/66 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   682.03 MiB
load_tensors:        CUDA0 model buffer size =  7862.38 MiB
load_tensors:        CUDA1 model buffer size =  7851.56 MiB
llama_context: constructing llama_context
llama_kv_cache_iswa: creating non-SWA KV cache, size = 8704 cells
llama_kv_cache: size =  204.00 MiB (  8704 cells,  12 layers,  1/1 seqs), K (f16):  102.00 MiB, V (f16):  102.00 MiB
llama_kv_cache: size =   18.00 MiB (   768 cells,  12 layers,  1/1 seqs), K (f16):    9.00 MiB, V (f16):    9.00 MiB
llama_memory_recurrent: size =  149.62 MiB (     1 cells,  64 layers,  1 seqs  0 rs_seq), R (f32):    5.62 MiB, S (f32):  144.00 MiB
sched_reserve:      CUDA0 compute buffer size =   254.08 MiB
sched_reserve:      CUDA1 compute buffer size =   537.07 MiB
sched_reserve:  CUDA_Host compute buffer size =   102.10 MiB
llama_context: constructing llama_context
llama_kv_cache: size =  198.00 MiB (  8448 cells,  12 layers,  1/1 seqs), K (f16):   99.00 MiB, V (f16):   99.00 MiB
llama_kv_cache: size =   18.00 MiB (   768 cells,  12 layers,  1/1 seqs), K (f16):    9.00 MiB, V (f16):    9.00 MiB
sched_reserve:      CUDA0 compute buffer size =   260.00 MiB
sched_reserve:      CUDA1 compute buffer size =   500.00 MiB
`
	m := ParseMemory(log)
	if !near(m.ModelMiB, 682.03+7862.38+7851.56) || !near(m.ContextMiB, 204+18+149.62) || !near(m.WorkingMiB, 260+537.07+102.10) {
		t.Errorf("memory = %s", m)
	}
}

// Review focus 5: a log without a line the CLI reads (a changed llama.cpp)
// gives "not recorded" for that figure and says which, never a crash or a
// wrong number. The same goes for the offload and flash-attention lines.
func TestMissingMemoryLinesAreNotRecorded(t *testing.T) {
	log := "load_tensors:        CUDA0 model buffer size =  2375.91 MiB\nllama_context: constructing llama_context\n"
	m := ParseMemory(log)
	if !near(m.ModelMiB, 2375.91) || m.ContextMiB != nil || m.WorkingMiB != nil || m.TotalMiB != nil {
		t.Errorf("memory = %s, want only the model recorded", m)
	}
	if got := strings.Join(m.Missing(), ","); got != "context cache,working buffers" {
		t.Errorf("missing = %q", got)
	}
	if m := ParseMemory(""); m.ModelMiB != nil || len(m.Missing()) != 3 {
		t.Errorf("empty log: %s, missing %v", m, m.Missing())
	}
	if m := ParseMemory("llama_kv_cache: size = lots MiB\n"); m.ContextMiB != nil {
		t.Errorf("unreadable figure recorded: %s", m)
	}

	o := ParseLog("load_tensors: offloaded all layers (37) to the GPU\nllama_context: flash attention on\n")
	if !o.LayersUnknown || !o.FlashAttentionUnknown {
		t.Errorf("changed lines: %+v, want layers and flash attention unknown", o)
	}
	if o := ParseLog(readFixture(t, "ok.log")); o.LayersUnknown || o.FlashAttentionUnknown {
		t.Errorf("v0.1 lines: %+v, want both known", o)
	}
}
