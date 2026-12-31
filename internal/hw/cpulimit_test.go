package hw

import (
	"fmt"
	"io/fs"
	"maps"
	"testing"
)

// files is a fake file system for CPULimit: path → contents; any other path
// doesn't exist.
func files(m map[string]string) func(string) ([]byte, error) {
	return func(p string) ([]byte, error) {
		if s, ok := m[p]; ok {
			return []byte(s), nil
		}
		return nil, fs.ErrNotExist
	}
}

// Spec v0.2 section 6: threads are llama.cpp's default, capped at the CPUs
// the process may use (a container's CPU quota, floored, at least 1; or its
// affinity mask). Evidence: a RunPod A100 container had a 13.6-CPU quota on a
// 128-core host, and llama.cpp's default of 128 threads made PP erratic.
func TestCPULimit(t *testing.T) {
	const host = "0-127\n"
	for _, c := range []struct {
		name     string
		goos     string
		files    map[string]string
		affinity int
		want     int
	}{
		{"cgroup v2 quota 13.6 on 128 cores", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "1360000 100000\n", "/sys/devices/system/cpu/online": host}, 128, 13},
		{"cgroup v2 no quota", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "max 100000\n", "/sys/devices/system/cpu/online": host}, 128, 0},
		{"no cgroup files at all", "linux", map[string]string{
			"/sys/devices/system/cpu/online": host}, 128, 0},
		{"quota above the core count", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "20000000 100000\n", "/sys/devices/system/cpu/online": host}, 128, 0},
		{"quota equal to the core count", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "12800000 100000\n", "/sys/devices/system/cpu/online": host}, 128, 0},
		{"quota under one CPU", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "50000 100000\n", "/sys/devices/system/cpu/online": host}, 128, 1},
		{"cgroup v1 quota", "linux", map[string]string{
			"/sys/fs/cgroup/cpu/cpu.cfs_quota_us":  "1360000\n",
			"/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
			"/sys/devices/system/cpu/online":       host}, 128, 13},
		{"cgroup v1 no quota (-1)", "linux", map[string]string{
			"/sys/fs/cgroup/cpu/cpu.cfs_quota_us":  "-1\n",
			"/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
			"/sys/devices/system/cpu/online":       host}, 128, 0},
		{"affinity mask smaller than the host", "linux", map[string]string{
			"/sys/devices/system/cpu/online": host}, 8, 8},
		{"affinity smaller than the quota", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "1360000 100000\n", "/sys/devices/system/cpu/online": host}, 6, 6},
		{"host with gaps in the online list", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "400000 100000\n", "/sys/devices/system/cpu/online": "0-3,8-11\n"}, 8, 4},
		{"Raspberry Pi 5, no limit", "linux", map[string]string{
			"/sys/fs/cgroup/cpu.max": "max 100000\n", "/sys/devices/system/cpu/online": "0-3\n"}, 4, 0},
		{"macOS is never capped", "darwin", map[string]string{
			"/sys/fs/cgroup/cpu.max": "100000 100000\n", "/sys/devices/system/cpu/online": host}, 2, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit(c.goos, files(c.files), c.affinity); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// topology is a host's sysfs with sockets × cores physical cores and
// threadsPerCore hyperthreads each, numbered like Linux on x86 (the second
// thread of every core after all the first ones), plus the given extra files.
func topology(sockets, cores, threadsPerCore int, extra map[string]string) map[string]string {
	m := map[string]string{}
	cpu := 0
	for th := 0; th < threadsPerCore; th++ {
		for s := 0; s < sockets; s++ {
			for c := 0; c < cores; c++ {
				dir := fmt.Sprintf("/sys/devices/system/cpu/cpu%d/topology/", cpu)
				m[dir+"physical_package_id"] = fmt.Sprintf("%d\n", s)
				m[dir+"core_id"] = fmt.Sprintf("%d\n", c)
				cpu++
			}
		}
	}
	m["/sys/devices/system/cpu/online"] = fmt.Sprintf("0-%d\n", cpu-1)
	maps.Copy(m, extra)
	return m
}

// Spec v0.2 section 6: the cap is on llama.cpp's default, which on Linux is
// the physical cores (distinct package/core pairs among the online CPUs), so
// -t is passed only when the limit is below that: a cap never raises threads.
func TestCPULimitCapsLlamaCppDefault(t *testing.T) {
	quota := func(q string) map[string]string { return map[string]string{"/sys/fs/cgroup/cpu.max": q + " 100000\n"} }
	for _, c := range []struct {
		name     string
		files    map[string]string
		affinity int
		want     int
	}{
		{"6 cores / 12 threads, quota 8: above the default of 6", topology(1, 6, 2, quota("800000")), 12, 0},
		{"6 cores / 12 threads, quota 4", topology(1, 6, 2, quota("400000")), 12, 4},
		{"6 cores / 12 threads, quota 6: equal to the default", topology(1, 6, 2, quota("600000")), 12, 0},
		{"64 cores / 128 threads, quota 13.6", topology(1, 64, 2, quota("1360000")), 128, 13},
		{"2 x 64 cores / 256 threads, quota 27.2", topology(2, 64, 2, quota("2720000")), 256, 27},
		{"6 cores / 12 threads, affinity 8: above the default", topology(1, 6, 2, nil), 8, 0},
		{"6 cores / 12 threads, affinity 4", topology(1, 6, 2, nil), 4, 4},
		{"no hyperthreads, quota 4 of 8", topology(1, 8, 1, quota("400000")), 8, 4},
		{"topology unreadable: logical count, quota 8 of 12", map[string]string{
			"/sys/fs/cgroup/cpu.max": "800000 100000\n", "/sys/devices/system/cpu/online": "0-11\n"}, 12, 8},
		{"topology partly unreadable: logical count", func() map[string]string {
			m := topology(1, 6, 2, quota("800000"))
			delete(m, "/sys/devices/system/cpu/cpu7/topology/core_id")
			return m
		}(), 12, 8},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), c.affinity); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

func TestParseCPUList(t *testing.T) {
	for in, want := range map[string]int{"0-127\n": 128, "0\n": 1, "0-3,8-11": 8, "0,2,4": 3, "": 0, "x": 0, "3-1": 0} {
		if got := ParseCPUList(in); got != want {
			t.Errorf("ParseCPUList(%q) = %d, want %d", in, got, want)
		}
	}
}
