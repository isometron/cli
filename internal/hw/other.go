//go:build !darwin && !linux

package hw

import (
	"fmt"
	"runtime"
)

// Detect is not supported on this operating system.
func Detect() (Machine, error) {
	return Machine{}, fmt.Errorf("hardware detection is not supported on %s yet", runtime.GOOS)
}
