//go:build linux

package hw

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
)

// Detect describes this Linux machine, including NVIDIA GPUs when
// nvidia-smi is available.
func Detect() (Machine, error) {
	m := Machine{OSFamily: "linux"}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		m.RAMBytes = ParseMeminfo(string(b))
	}
	if m.RAMBytes == 0 {
		return Machine{}, fmt.Errorf("could not read total memory from /proc/meminfo")
	}
	// In a container (RunPod, Vast.ai, Docker), /proc/meminfo shows the host's
	// RAM; the container's cgroup limit is what the benchmark can really use.
	for _, f := range []string{"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"} {
		if b, err := os.ReadFile(f); err == nil {
			limit, ok := ParseCgroupMemoryLimit(string(b))
			m.RAMBytes = EffectiveRAM(m.RAMBytes, limit, ok)
			break
		}
	}
	// A container's CPU quota can be far below the host's cores, which
	// llama.cpp's default thread count follows (spec v0.2 section 6).
	m.CPULimit = CPULimit(runtime.GOOS, os.ReadFile, runtime.NumCPU())
	cpuinfo, _ := os.ReadFile("/proc/cpuinfo")
	var lscpu []byte
	if ParseCPUInfo(string(cpuinfo)) == "" {
		lscpu, _ = exec.Command("lscpu").Output() // only when cpuinfo names no CPU
	}
	m.CPU = CPUName(string(cpuinfo), string(lscpu), runtime.GOARCH)
	// Single-board computers (Raspberry Pi) name the board in the device tree.
	if b, err := os.ReadFile("/proc/device-tree/model"); err == nil {
		m.Board = ParseDeviceTreeModel(b)
	}
	if b, err := os.ReadFile("/etc/os-release"); err == nil {
		m.OS, m.OSVersion = ParseOSRelease(string(b))
	}
	if m.OS == "" {
		m.OS = "Linux"
	}
	if b, err := os.ReadFile("/proc/sys/kernel/osrelease"); err == nil {
		m.Kernel = strings.TrimSpace(string(b))
	}
	if _, err := exec.LookPath("nvidia-smi"); err == nil {
		out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").Output()
		if err != nil {
			return Machine{}, fmt.Errorf("nvidia-smi failed: %w", err)
		}
		if m.GPUs, m.GPUDriver, err = ParseNvidiaSMI(string(out)); err != nil {
			return Machine{}, err
		}
		if out, err := exec.Command("nvidia-smi").Output(); err == nil {
			m.CUDAVersion = ParseCUDAVersion(string(out))
		}
	}
	return m, nil
}
