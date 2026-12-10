//go:build unix

package bench

import (
	"os/exec"
	"syscall"
)

// killedBySignalKill reports whether the process ended from SIGKILL, which is
// how Linux's OOM killer (and macOS under memory pressure) stops it.
func killedBySignalKill(exitErr *exec.ExitError) bool {
	ws, ok := exitErr.Sys().(syscall.WaitStatus)
	return ok && ws.Signaled() && ws.Signal() == syscall.SIGKILL
}
