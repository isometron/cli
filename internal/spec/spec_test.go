package spec

import (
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

func TestBenchArgs(t *testing.T) {
	got := BenchArgs("/m.gguf", 8192)
	want := []string{"-m", "/m.gguf", "-p", "512", "-n", "128", "-d", "8192", "-r", "5",
		"-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", "2048", "-ub", "512", "-o", "json", "-v"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BenchArgs = %v\nwant       %v", got, want)
	}
}
