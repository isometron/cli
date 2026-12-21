package hw

import (
	"bufio"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// ParseNvidiaSMI parses the output of
// nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
// (memory in MiB).
func ParseNvidiaSMI(csv string) (gpus []GPU, driver string, err error) {
	for _, line := range strings.Split(strings.TrimSpace(csv), "\n") {
		f := strings.Split(line, ",")
		if len(f) != 3 {
			return nil, "", fmt.Errorf("unexpected nvidia-smi line %q", line)
		}
		mib, err := strconv.ParseInt(strings.TrimSpace(f[1]), 10, 64)
		if err != nil {
			return nil, "", fmt.Errorf("unexpected GPU memory in %q", line)
		}
		gpus = append(gpus, GPU{Name: strings.TrimSpace(f[0]), MemoryBytes: mib << 20})
		driver = strings.TrimSpace(f[2])
	}
	return gpus, driver, nil
}

var cudaVersionRe = regexp.MustCompile(`CUDA Version:\s*([0-9.]+)`)

// ParseCUDAVersion extracts the CUDA version from nvidia-smi's header, or "".
func ParseCUDAVersion(nvidiaSMIOutput string) string {
	if m := cudaVersionRe.FindStringSubmatch(nvidiaSMIOutput); m != nil {
		return m[1]
	}
	return ""
}

// ParseMeminfo returns MemTotal from /proc/meminfo in bytes, or 0.
func ParseMeminfo(s string) int64 {
	for _, line := range lines(s) {
		if rest, ok := strings.CutPrefix(line, "MemTotal:"); ok {
			f := strings.Fields(rest)
			if len(f) >= 1 {
				kb, err := strconv.ParseInt(f[0], 10, 64)
				if err == nil {
					return kb * 1024
				}
			}
		}
	}
	return 0
}

// ParseCPUInfo returns the CPU name from /proc/cpuinfo: "model name" on x86,
// falling back to "Model" or "Hardware" on ARM. Only these keys are read.
func ParseCPUInfo(s string) string {
	values := map[string]string{}
	for _, line := range lines(s) {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		if _, seen := values[k]; !seen {
			values[k] = strings.TrimSpace(v)
		}
	}
	for _, k := range []string{"model name", "Model", "Hardware"} {
		if v := values[k]; v != "" {
			return v
		}
	}
	return ""
}

// CPUName is the CPU's name for the result file, which must not be empty:
// /proc/cpuinfo's name, else lscpu's "Model name", else "unknown <arch> CPU"
// (some ARM VMs list neither).
func CPUName(cpuinfo, lscpu, arch string) string {
	if name := ParseCPUInfo(cpuinfo); name != "" {
		return name
	}
	for _, line := range lines(lscpu) {
		if rest, ok := strings.CutPrefix(line, "Model name:"); ok {
			if name := strings.TrimSpace(rest); name != "" && name != "-" {
				return name
			}
		}
	}
	return "unknown " + arch + " CPU"
}

// ParseOSRelease returns NAME and VERSION_ID from /etc/os-release.
func ParseOSRelease(s string) (name, version string) {
	for _, line := range lines(s) {
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		v = strings.Trim(v, `"`)
		switch k {
		case "NAME":
			name = v
		case "VERSION_ID":
			version = v
		}
	}
	return name, version
}

// ParseSysctl parses `sysctl -n machdep.cpu.brand_string hw.memsize`.
func ParseSysctl(s string) (cpu string, memBytes int64, err error) {
	l := lines(strings.TrimSpace(s))
	if len(l) != 2 {
		return "", 0, fmt.Errorf("unexpected sysctl output %q", s)
	}
	memBytes, err = strconv.ParseInt(strings.TrimSpace(l[1]), 10, 64)
	if err != nil {
		return "", 0, fmt.Errorf("unexpected hw.memsize %q", l[1])
	}
	return strings.TrimSpace(l[0]), memBytes, nil
}

// ParseSwVers returns ProductVersion from sw_vers output.
func ParseSwVers(s string) string {
	for _, line := range lines(s) {
		if rest, ok := strings.CutPrefix(line, "ProductVersion:"); ok {
			return strings.TrimSpace(rest)
		}
	}
	return ""
}

func lines(s string) []string {
	var out []string
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		out = append(out, sc.Text())
	}
	return out
}

// ParseCgroupMemoryLimit reads a cgroup memory limit file (v2 memory.max or
// v1 memory.limit_in_bytes). It returns false when there is no limit: "max",
// or v1's near-2^63 "unlimited" value.
func ParseCgroupMemoryLimit(s string) (int64, bool) {
	n, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil || n <= 0 || n >= 1<<62 {
		return 0, false
	}
	return n, true
}

// EffectiveRAM is the memory a benchmark can use: the host's RAM, or a
// container's memory limit when that is smaller.
func EffectiveRAM(host, limit int64, limited bool) int64 {
	if limited && limit < host {
		return limit
	}
	return host
}

// ParseDeviceTreeModel returns the board name from /proc/device-tree/model
// (e.g. "Raspberry Pi 5 Model B Rev 1.1"), dropping the trailing NUL.
func ParseDeviceTreeModel(b []byte) string {
	return strings.TrimSpace(strings.TrimRight(string(b), "\x00"))
}
