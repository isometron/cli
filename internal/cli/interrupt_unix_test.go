//go:build unix

package cli

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/sensors"
)

// `kill <pid>` (SIGTERM, e.g. stopping a nohup run) stops the run like Ctrl-C:
// one "interrupted" line, nothing started afterwards, no "context canceled" noise.
func TestSIGTERMStopsRunCleanly(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HTTPS_PROXY", "http://127.0.0.1:1") // a download would fail fast
	// A sparse 4 GB file under the model's name: hashing it keeps the run busy
	// when SIGTERM arrives, without using disk or network.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(filepath.Join(dir, "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), 4<<30); err != nil {
		t.Fatal(err)
	}

	time.AfterFunc(300*time.Millisecond, func() { _ = syscall.Kill(os.Getpid(), syscall.SIGTERM) })
	var out, errb bytes.Buffer
	done := make(chan int)
	go func() {
		done <- Main([]string{"run", "--yes", "--models", "qwen3-4b,qwen3.5-9b", "--models-dir", dir, "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13368)}, &out, &errb)
	}()
	select {
	case code := <-done:
		all := out.String() + errb.String()
		if code != 1 {
			t.Errorf("exit code = %d, want 1", code)
		}
		if n := strings.Count(all, "interrupted"); n != 1 {
			t.Errorf("%d 'interrupted' lines, want 1:\n%s", n, all)
		}
		if strings.Contains(all, "context canceled") || strings.Contains(all, "qwen3.5-9b: downloading") {
			t.Errorf("work continued after SIGTERM:\n%s", all)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("run did not stop within 10s of SIGTERM")
	}
}

// Review focus 1: Ctrl-C (here SIGTERM) during the 60-second pause stops the
// run promptly; llama-bench never starts and no result file is written.
func TestInterruptDuringCooldownWritesNothing(t *testing.T) {
	noNetwork(t)
	fakeModel(t)
	marker := filepath.Join(t.TempDir(), "calls")
	bin := benchScript(t, `echo run >> "`+marker+`"; exit 1`)
	old := bench.Sleep
	bench.Sleep = func(ctx context.Context, d time.Duration) error {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(d):
			return nil
		}
	}
	t.Cleanup(func() { bench.Sleep = old })

	out := filepath.Join(t.TempDir(), "results")
	time.AfterFunc(300*time.Millisecond, func() { _ = syscall.Kill(os.Getpid(), syscall.SIGTERM) })
	var stdout, errb bytes.Buffer
	start := time.Now()
	code := Main([]string{"run", "--yes", "--no-sustained", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if took := time.Since(start); took > 10*time.Second {
		t.Errorf("run took %s after SIGTERM during the pause", took)
	}
	if code != 1 || !strings.Contains(all, "qwen3-4b: interrupted; no result file written") {
		t.Errorf("exit %d, output:\n%s", code, all)
	}
	if !strings.Contains(all, "cooling down (60 s)") {
		t.Errorf("no cool-down line:\n%s", all)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Error("llama-bench started after the interrupt")
	}
	if entries, _ := os.ReadDir(out); len(entries) != 0 {
		t.Errorf("result files written: %v", entries)
	}
}

// Review focus 1: Ctrl-C during the 10-minute sustained test stops it
// promptly; no sustained file is written and no model is benchmarked.
func TestInterruptDuringSustainedWritesNothing(t *testing.T) {
	noNetwork(t)
	fakeModel(t)
	marker := filepath.Join(t.TempDir(), "calls")
	bin := benchScript(t, `echo "$@" >> "`+marker+`"; exec sleep 5`)
	out := filepath.Join(t.TempDir(), "results")
	time.AfterFunc(300*time.Millisecond, func() { _ = syscall.Kill(os.Getpid(), syscall.SIGTERM) })
	var stdout, errb bytes.Buffer
	start := time.Now()
	code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if took := time.Since(start); took > 4*time.Second {
		t.Errorf("run took %s after SIGTERM during the sustained test", took)
	}
	if code != 1 || !strings.Contains(all, "sustained test: interrupted; no result file written") {
		t.Errorf("exit %d, output:\n%s", code, all)
	}
	calls, _ := os.ReadFile(marker)
	if strings.Contains(string(calls), "-p 512") {
		t.Errorf("a model was benchmarked after the interrupt:\n%s", calls)
	}
	if entries, _ := os.ReadDir(out); len(entries) != 0 {
		t.Errorf("result files written: %v", entries)
	}
}

// Ctrl-C (here SIGTERM) while the sensors are read right after the sustained
// test: the run says no result file was written, so none is.
func TestInterruptAfterSustainedTestWritesNothing(t *testing.T) {
	noNetwork(t)
	m4Machine(t)
	fakeModel(t)
	bin, _ := workingBench(t)
	reads := 0
	old := readSensors
	readSensors = func(ctx context.Context) []sensors.Reading {
		reads++
		if reads == 2 { // after the sustained test
			_ = syscall.Kill(os.Getpid(), syscall.SIGTERM)
			select {
			case <-ctx.Done():
			case <-time.After(5 * time.Second):
			}
		}
		return []sensors.Reading{}
	}
	t.Cleanup(func() { readSensors = old })

	out := filepath.Join(t.TempDir(), "results")
	var stdout, errb bytes.Buffer
	code := Main([]string{"run", "--yes", "--models", "qwen3-4b", "--out", out, "--no-update-check", "--llama-bench", bin}, &stdout, &errb)
	all := stdout.String() + errb.String()
	if code != 1 || !strings.Contains(all, "sustained test: interrupted; no result file written") {
		t.Errorf("exit %d, want 1 and the interrupted line:\n%s", code, all)
	}
	if entries, _ := os.ReadDir(out); len(entries) != 0 {
		t.Errorf("result files written after Ctrl-C: %v\n%s", entries, all)
	}
}
