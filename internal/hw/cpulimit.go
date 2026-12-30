package hw

import (
	"strconv"
	"strings"
)

// CPULimit is the thread cap for llama-bench (spec v0.2 section 6): the
// number of CPUs this process may actually use, when that is fewer than the
// machine's logical CPUs; 0 when there is no such limit, and llama.cpp's
// default thread count is kept.
//
// The CPUs it may use are the smaller of a container's CPU quota (cgroup v2
// cpu.max or v1 cpu.cfs_quota_us / cpu.cfs_period_us, floored to whole CPUs
// and at least 1) and the CPUs in its affinity mask (affinity: Go's
// runtime.NumCPU reflects it on Linux). llama.cpp sizes its default from the
// host's cores, which in a container can be many more than its quota. macOS
// has neither limit, so it is never capped. readFile is os.ReadFile outside
// tests.
func CPULimit(goos string, readFile func(string) ([]byte, error), affinity int) int {
	if goos != "linux" {
		return 0
	}
	host := 0
	if b, err := readFile("/sys/devices/system/cpu/online"); err == nil {
		host = ParseCPUList(string(b))
	}
	if host <= 0 {
		host = affinity // unknown: only a quota can cap
	}
	limit := host
	if affinity > 0 && affinity < limit {
		limit = affinity
	}
	if q, ok := cgroupCPUQuota(readFile); ok && q < limit {
		limit = q
	}
	if limit < host {
		return limit
	}
	return 0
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
	s = strings.TrimSpace(s)
	if s == "" {
		return 0
	}
	n := 0
	for _, part := range strings.Split(s, ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return 0
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil || b < a {
				return 0
			}
		}
		n += b - a + 1
	}
	return n
}
