package spec

import (
	"os"
	"reflect"
	"testing"
)

func TestModelsLoaded(t *testing.T) {
	ms := Models()
	if len(ms) != 6 {
		t.Fatalf("len(Models()) = %d, want 6", len(ms))
	}
	if ms[0].ID != "qwen3-4b" {
		t.Errorf("first model = %q, want qwen3-4b", ms[0].ID)
	}
	if ms[5].ID != "gpt-oss-120b" {
		t.Errorf("last model = %q, want gpt-oss-120b", ms[5].ID)
	}
}

func TestByID(t *testing.T) {
	m, ok := ByID("gpt-oss-20b")
	if !ok {
		t.Fatal("ByID(gpt-oss-20b) not found")
	}
	if m.GGUF.Quantization != "MXFP4" {
		t.Errorf("quantization = %q, want MXFP4", m.GGUF.Quantization)
	}
	if m.GGUF.SizeBytes != 12109566624 {
		t.Errorf("size = %d, want 12109566624", m.GGUF.SizeBytes)
	}
	if _, ok := ByID("llama-70b"); ok {
		t.Error("ByID(llama-70b) found, want not found")
	}
}

// Spec v0.2 section 4: 7 repeats (the first 2 are warm-up, discarded later).
func TestBenchArgsSevenRepeats(t *testing.T) {
	got := BenchArgs("/m.gguf", 8192, 0)
	want := []string{"-m", "/m.gguf", "-p", "512", "-n", "128", "-d", "8192", "-r", "7",
		"-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", "2048", "-ub", "512", "-o", "json", "-v"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BenchArgs = %v\nwant       %v", got, want)
	}
}

// Spec v0.2 section 6: threads are llama.cpp's default unless the process may
// use fewer CPUs than the machine has; then -t is that number.
func TestThreadsPassedOnlyWhenCapped(t *testing.T) {
	got := BenchArgs("/m.gguf", 0, 13)
	want := []string{"-m", "/m.gguf", "-p", "512", "-n", "128", "-d", "0", "-r", "7",
		"-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", "2048", "-ub", "512", "-t", "13", "-o", "json", "-v"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BenchArgs capped = %v\nwant              %v", got, want)
	}
	got = SustainedArgs("/q.gguf", 13)
	want = []string{"-m", "/q.gguf", "-p", "0", "-n", "128", "-d", "0", "-r", "1",
		"-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", "2048", "-ub", "512", "-t", "13", "-o", "json"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SustainedArgs capped = %v\nwant                  %v", got, want)
	}
}

// Spec v0.2 section 6: the sustained test's command, without -v.
func TestSustainedArgs(t *testing.T) {
	got := SustainedArgs("/q.gguf", 0)
	want := []string{"-m", "/q.gguf", "-p", "0", "-n", "128", "-d", "0", "-r", "1",
		"-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", "2048", "-ub", "512", "-o", "json"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SustainedArgs = %v\nwant           %v", got, want)
	}
}

// Every model carries a memory-needed figure for every spec depth (0 until
// the reference runs measure it).
func TestModelsCarryMemoryNeeded(t *testing.T) {
	if Version != "0.2" {
		t.Errorf("Version = %q, want 0.2", Version)
	}
	for _, m := range Models() {
		if len(m.MemoryNeededMiB) != len(Depths) {
			t.Errorf("%s: memory_needed_mib has %d depths, want %d", m.ID, len(m.MemoryNeededMiB), len(Depths))
		}
		for _, d := range Depths {
			v, ok := m.MemoryNeededMiB[d]
			if !ok || v < 0 {
				t.Errorf("%s: memory_needed_mib[%d] = %d (present %v), want >= 0", m.ID, d, v, ok)
			}
		}
	}
}

// Every standard model needs measured memory figures before a release, or the
// "did not fit (predicted)" rule can't work (spec v0.2 section 6). The figures
// come from reference runs (CLI v0.4 plan, Task 8); until then this only runs
// in the release workflow, which sets ISOMETRON_RELEASE_CHECK=1.
func TestMemoryNeededFilledForRelease(t *testing.T) {
	if os.Getenv("ISOMETRON_RELEASE_CHECK") != "1" {
		t.Skip("release check only (set ISOMETRON_RELEASE_CHECK=1)")
	}
	for _, m := range Models() {
		for _, d := range Depths {
			if m.MemoryNeededMiB[d] <= 0 {
				t.Errorf("%s at depth %d: memory needed is not measured yet", m.ID, d)
			}
		}
	}
}
