//go:build unix

package submit

import (
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// A named pipe (or /dev/zero) would block or never end: refuse it before reading.
func TestCheckFileRefusesNonRegular(t *testing.T) {
	fifo := filepath.Join(t.TempDir(), "pipe.json")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Skip("no mkfifo:", err)
	}
	for _, path := range []string{fifo, "/dev/zero"} {
		done := make(chan error, 1)
		go func() { _, err := CheckFile(path); done <- err }()
		select {
		case err := <-done:
			if err == nil || !strings.Contains(err.Error(), "isn't a regular file") {
				t.Errorf("CheckFile(%s) = %v", path, err)
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("CheckFile(%s) hung", path)
		}
	}
}
