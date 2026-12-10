//go:build unix

package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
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
		done <- Main([]string{"run", "--yes", "--models", "qwen3-4b,qwen3.5-9b", "--models-dir", dir, "--no-update-check", "--llama-bench", fakeLlamaBench(t, 13041)}, &out, &errb)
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
