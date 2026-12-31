package hw

import (
	"strconv"
	"strings"
)

// CPULimit is the thread cap for llama-bench (spec v0.2 section 6):
// llama.cpp's default thread count, capped at the number of CPUs this process
// may actually use. It returns that number when it is below llama.cpp's
// default, and 0 otherwise (no -t: the default is kept), so a cap never
// raises the thread count.
//
// The CPUs it may use are the smaller of a container's CPU quota (cgroup v2
// cpu.max or v1 cpu.cfs_quota_us / cpu.cfs_period_us, floored to whole CPUs
// and at least 1) and the CPUs in its affinity mask (affinity: Go's
// runtime.NumCPU reflects it on Linux). llama.cpp's default is the host's
// physical cores (see defaultThreads), which in a container can be many more
// than its quota. macOS has neither limit, so it is never capped. readFile is
// os.ReadFile outside tests.
func CPULimit(goos string, readFile func(string) ([]byte, error), affinity int) int {
	if goos != "linux" {
		return 0
	}
	def := defaultThreads(readFile)
	if def <= 0 {
		def = affinity // unknown: only a quota can cap
	}
	limit := def
	if affinity > 0 && affinity < limit {
		limit = affinity
	}
	if q, ok := cgroupCPUQuota(readFile); ok && q < limit {
		limit = q
	}
	if limit < def {
		return limit
	}
	return 0
}

// defaultThreads estimates llama.cpp's default thread count on Linux: its
// physical cores, counted as the distinct (physical_package_id, core_id)
// pairs among the online CPUs (llama.cpp counts cores, not hyperthreads; on
// hybrid x86 it takes the performance cores, which sysfs doesn't tell apart,
// so this counts every physical core). When the topology can't be read it is
// the logical CPU count, and 0 when even that is unknown.
func defaultThreads(readFile func(string) ([]byte, error)) int {
	b, err := readFile("/sys/devices/system/cpu/online")
	if err != nil {
		return 0
	}
	cpus := parseCPUIDs(string(b))
	type core struct{ pkg, id string }
	cores := map[core]bool{}
	for _, cpu := range cpus {
		dir := "/sys/devices/system/cpu/cpu" + strconv.Itoa(cpu) + "/topology/"
		pkg, err1 := readFile(dir + "physical_package_id")
		id, err2 := readFile(dir + "core_id")
		if err1 != nil || err2 != nil {
			return len(cpus) // topology unreadable: the logical count
		}
		cores[core{strings.TrimSpace(string(pkg)), strings.TrimSpace(string(id))}] = true
	}
	return len(cores)
}

// cgroupCPUQuota reads a container's CPU quota in whole CPUs (floored, at
// least 1); false when there is none ("max" or -1) or it can't be read.
func cgroupCPUQuota(readFile func(string) ([]byte, error)) (int, bool) {
	var quota, period string
	if b, err := readFile("/sys/fs/cgroup/cpu.max"); err == nil {
		f := strings.Fields(string(b))
		if len(f) != 2 {
			return 0, false
		}
		quota, period = f[0], f[1]
	} else {
		q, err1 := readFile("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
		p, err2 := readFile("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
		if err1 != nil || err2 != nil {
			return 0, false
		}
		quota, period = strings.TrimSpace(string(q)), strings.TrimSpace(string(p))
	}
	q, err1 := strconv.ParseInt(quota, 10, 64) // "max" fails here: no limit
	p, err2 := strconv.ParseInt(period, 10, 64)
	if err1 != nil || err2 != nil || q <= 0 || p <= 0 {
		return 0, false
	}
	return max(int(q/p), 1), true
}

// ParseCPUList counts the CPUs in a Linux CPU list such as "0-127" or
// "0-3,8-11" (/sys/devices/system/cpu/online); 0 when it can't be read.
func ParseCPUList(s string) int {
	return len(parseCPUIDs(s))
}

// parseCPUIDs lists the CPUs in a Linux CPU list; nil when it can't be read.
func parseCPUIDs(s string) []int {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	var ids []int
	for _, part := range strings.Split(s, ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return nil
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil || b < a {
				return nil
			}
		}
		for cpu := a; cpu <= b; cpu++ {
			ids = append(ids, cpu)
		}
	}
	return ids
}
