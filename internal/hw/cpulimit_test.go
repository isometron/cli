package hw

import (
	"fmt"
	"io/fs"
	"maps"
	"strings"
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

// with is m plus the given path → contents pairs.
func with(m map[string]string, kv ...string) map[string]string {
	m = maps.Clone(m)
	for i := 0; i+1 < len(kv); i += 2 {
		m[kv[i]] = kv[i+1]
	}
	return m
}

// A container whose /sys/fs/cgroup/cpu.max says "max" but whose own cgroup
// (named in /proc/self/cgroup) has a quota: the quota is found.
func TestCPULimitFollowsCgroupPath(t *testing.T) {
	host := topology(1, 64, 2, nil) // llama.cpp's default: 64
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"quota on the container's cgroup", with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu.max", "max 100000\n",
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", "400000 100000\n"), 4},
		{"no cpu.max at the root at all", with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", "400000 100000\n"), 4},
		{"quota on a parent only", with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu.max", "max 100000\n",
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", "max 100000\n",
			"/sys/fs/cgroup/kubepods/pod1/cpu.max", "600000 100000\n"), 6},
		{"private namespace: path is /, root quota (RunPod)", with(host,
			"/proc/self/cgroup", "0::/\n",
			"/sys/fs/cgroup/cpu.max", "1360000 100000\n"), 13},
		{"no limit anywhere along the path", with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu.max", "max 100000\n",
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", "max 100000\n"), 0},
		{"quota on the path above llama.cpp's default", with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", "9000000 100000\n"), 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), 128); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// The cgroup v1 equivalent: the line whose controllers include cpu (in any
// order), walked under /sys/fs/cgroup/cpu or /sys/fs/cgroup/cpu,cpuacct.
func TestCPULimitFollowsCgroupPathV1(t *testing.T) {
	host := topology(1, 64, 2, nil)
	v1 := func(proc, dir, quota string) map[string]string {
		return with(host,
			"/proc/self/cgroup", proc,
			"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "-1\n",
			"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n",
			dir+"/cpu.cfs_quota_us", quota,
			dir+"/cpu.cfs_period_us", "100000\n")
	}
	const procs = "12:memory:/kubepods/pod1/ctr\n4:cpu,cpuacct:/kubepods/pod1/ctr\n1:name=systemd:/kubepods/pod1/ctr\n"
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"cpu,cpuacct mount", v1(procs, "/sys/fs/cgroup/cpu,cpuacct/kubepods/pod1/ctr", "400000\n"), 4},
		{"cpu mount", v1(procs, "/sys/fs/cgroup/cpu/kubepods/pod1/ctr", "400000\n"), 4},
		{"controllers in the other order", v1("4:cpuacct,cpu:/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu,cpuacct/kubepods/pod1/ctr", "400000\n"), 4},
		{"cpu on its own line", v1("3:cpu:/kubepods/pod1/ctr\n2:cpuacct:/elsewhere\n",
			"/sys/fs/cgroup/cpu/kubepods/pod1/ctr", "400000\n"), 4},
		{"a cpuset-only line is not cpu", v1("4:cpuset:/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu,cpuacct/kubepods/pod1/ctr", "400000\n"), 0},
		{"-1 on the path: no limit", v1(procs, "/sys/fs/cgroup/cpu,cpuacct/kubepods/pod1/ctr", "-1\n"), 0},
		{"private namespace: path is /, root quota 27.2", with(host,
			"/proc/self/cgroup", "4:cpu,cpuacct:/\n",
			"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "2720000\n",
			"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n",
			"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "2720000\n",
			"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"), 27},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), 128); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// A limit on a parent cgroup and a looser one on the child (or the other way
// round): the smallest along the path wins.
func TestCPULimitSmallestAlongPath(t *testing.T) {
	host := topology(1, 64, 2, nil)
	path := func(root, parent, child string) map[string]string {
		return with(host,
			"/proc/self/cgroup", "0::/kubepods/pod1/ctr\n",
			"/sys/fs/cgroup/cpu.max", root,
			"/sys/fs/cgroup/kubepods/pod1/cpu.max", parent,
			"/sys/fs/cgroup/kubepods/pod1/ctr/cpu.max", child)
	}
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"parent 2, child 8", path("max 100000\n", "200000 100000\n", "800000 100000\n"), 2},
		{"parent 8, child 2", path("max 100000\n", "800000 100000\n", "200000 100000\n"), 2},
		{"root 3, parent 8, child 5", path("300000 100000\n", "800000 100000\n", "500000 100000\n"), 3},
		{"different periods: 2.5 beats 3", path("max 100000\n", "150000 50000\n", "500000 200000\n"), 2},
		{"a garbled level is no limit there", path("max 100000\n", "garbage\n", "500000 100000\n"), 5},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), 128); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// The cgroup v1 equivalent of TestCPULimitSmallestAlongPath.
func TestCPULimitSmallestAlongPathV1(t *testing.T) {
	host := topology(1, 64, 2, nil)
	const m = "/sys/fs/cgroup/cpu,cpuacct"
	path := func(parent, child string) map[string]string {
		return with(host,
			"/proc/self/cgroup", "4:cpu,cpuacct:/kubepods/pod1/ctr\n",
			m+"/cpu.cfs_quota_us", "-1\n", m+"/cpu.cfs_period_us", "100000\n",
			m+"/kubepods/pod1/cpu.cfs_quota_us", parent, m+"/kubepods/pod1/cpu.cfs_period_us", "100000\n",
			m+"/kubepods/pod1/ctr/cpu.cfs_quota_us", child, m+"/kubepods/pod1/ctr/cpu.cfs_period_us", "100000\n")
	}
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"parent 2, child 8", path("200000\n", "800000\n"), 2},
		{"parent 8, child 2", path("800000\n", "200000\n"), 2},
		{"parent -1, child 6", path("-1\n", "600000\n"), 6},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), 128); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// Both a cgroup v2 cpu.max and v1 cfs files: the smaller quota wins
// (ruling 1, v0.4.1). A hybrid host (systemd's v2 hierarchy alongside v1
// controllers) lists a "0::/user.slice/…" line next to the v1 cpu line; the
// v1 quota on the container's cgroup is found.
func TestCPULimitV2AndV1Together(t *testing.T) {
	host := topology(1, 64, 2, nil)
	const m = "/sys/fs/cgroup/cpu,cpuacct"
	const id = "4f1c2b9a8d7e6f5a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a"
	both := func(v2, v1 string) map[string]string {
		return with(host,
			"/sys/fs/cgroup/cpu.max", v2,
			m+"/cpu.cfs_quota_us", v1, m+"/cpu.cfs_period_us", "100000\n")
	}
	hybrid := func(v2, v1 string) map[string]string {
		return with(host,
			"/proc/self/cgroup", "12:memory:/docker/"+id+"\n4:cpu,cpuacct:/docker/"+id+"\n1:name=systemd:/docker/"+id+"\n0::/user.slice/user-1000.slice/session-3.scope\n",
			"/sys/fs/cgroup/user.slice/cpu.max", v2,
			m+"/cpu.cfs_quota_us", "-1\n", m+"/cpu.cfs_period_us", "100000\n",
			m+"/docker/"+id+"/cpu.cfs_quota_us", v1, m+"/docker/"+id+"/cpu.cfs_period_us", "100000\n")
	}
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"v2 8, v1 4: v1 wins", both("800000 100000\n", "400000\n"), 4},
		{"v2 4, v1 8: v2 wins", both("400000 100000\n", "800000\n"), 4},
		{"v2 max, v1 6", both("max 100000\n", "600000\n"), 6},
		{"v2 6, v1 -1", both("600000 100000\n", "-1\n"), 6},
		{"hybrid host: v1 quota on the docker cgroup", hybrid("max 100000\n", "400000\n"), 4},
		{"hybrid host: a smaller v2 quota on user.slice", hybrid("200000 100000\n", "400000\n"), 2},
		{"hybrid host: no quota anywhere", hybrid("max 100000\n", "-1\n"), 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CPULimit("linux", files(c.files), 128); got != c.want {
				t.Errorf("CPULimit = %d, want %d", got, c.want)
			}
		})
	}
}

// An unreadable, empty or garbled /proc/self/cgroup falls back to today's
// fixed paths (/sys/fs/cgroup/cpu.max, then /sys/fs/cgroup/cpu/...), with no
// crash and no read outside /sys/fs/cgroup.
func TestCPULimitBadProcCgroup(t *testing.T) {
	host := topology(1, 64, 2, nil)
	fixed := map[string]map[string]string{
		"v2 root quota": with(host, "/sys/fs/cgroup/cpu.max", "1360000 100000\n"),
		"v2 root max":   with(host, "/sys/fs/cgroup/cpu.max", "max 100000\n"),
		"v1 root quota": with(host,
			"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "1360000\n",
			"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"),
		"nothing": host,
	}
	procs := map[string]*string{
		"missing":           nil,
		"empty":             ptr(""),
		"garbage":           ptr("hello world\n\x00\xff"),
		"no path":           ptr("0::\n"),
		"relative path":     ptr("0::kubepods\n"),
		"escapes the mount": ptr("0::/../../etc\n4:cpu,cpuacct:/../../etc\n"),
		"too few fields":    ptr("0:/x\n4:cpu\n"),
		"only colons":       ptr("::::\n"),
	}
	// Decoys: quotas that a walk following a bad path would find.
	decoys := []string{
		"/sys/fs/cgroup/etc/cpu.max", "100000 100000\n",
		"/sys/fs/cgroup/kubepods/cpu.max", "100000 100000\n",
		"/sys/fs/cgroup/x/cpu.max", "100000 100000\n",
		"/sys/fs/cgroup/cpu/etc/cpu.cfs_quota_us", "100000\n",
		"/sys/fs/cgroup/cpu/etc/cpu.cfs_period_us", "100000\n",
	}
	for fname, fs := range fixed {
		fs = with(fs, decoys...)
		want := CPULimit("linux", files(fs), 128) // today's result
		for pname, proc := range procs {
			t.Run(fname+"/"+pname, func(t *testing.T) {
				m := fs
				if proc != nil {
					m = with(fs, "/proc/self/cgroup", *proc)
				}
				read := files(m)
				var outside []string
				spy := func(p string) ([]byte, error) {
					if p != "/proc/self/cgroup" && !strings.HasPrefix(p, "/sys/") {
						outside = append(outside, p)
					}
					if strings.Contains(p, "..") {
						outside = append(outside, p)
					}
					return read(p)
				}
				if got := CPULimit("linux", spy, 128); got != want {
					t.Errorf("CPULimit = %d, want today's %d", got, want)
				}
				if len(outside) > 0 {
					t.Errorf("read outside /sys: %q", outside)
				}
			})
		}
	}
}

func ptr(s string) *string { return &s }
