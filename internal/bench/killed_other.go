//go:build !unix

package bench

import "os/exec"

func killedBySignalKill(*exec.ExitError) bool { return false }
