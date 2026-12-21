//go:build darwin

package hw

import (
	"fmt"
	"os/exec"
	"runtime"
	"strings"
)

// Detect describes this Mac.
func Detect() (Machine, error) {
	out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize").Output()
	if err != nil {
		return Machine{}, fmt.Errorf("reading sysctl: %w", err)
	}
	cpu, mem, err := ParseSysctl(string(out))
	if err != nil {
		return Machine{}, err
	}
	if cpu == "" {
		cpu = CPUName("", "", runtime.GOARCH)
	}
	m := Machine{OSFamily: "darwin", OS: "macOS", CPU: cpu, RAMBytes: mem}
	if strings.HasPrefix(cpu, "Apple ") {
		m.AppleChip = cpu
	}
	if out, err := exec.Command("sw_vers").Output(); err == nil {
		m.OSVersion = ParseSwVers(string(out))
	}
	return m, nil
}
