package bench

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// sourceScript runs body in bash after loading rented-gpu.sh's functions
// (ISOMETRON_SOURCE_ONLY makes it stop before doing anything). It reads the
// script first so Go's test cache counts it as an input: an edit to the
// script alone re-runs these tests. A body that hangs is killed after a
// minute.
func sourceScript(t *testing.T, body string, stdin string, env ...string) (string, error) {
	t.Helper()
	script, err := filepath.Abs("../../scripts/rented-gpu.sh")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.ReadFile(script); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "bash", "-c", `ISOMETRON_SOURCE_ONLY=1 . "$0" && `+body, script)
	cmd.WaitDelay = time.Second
	cmd.Stdin = strings.NewReader(stdin)
	cmd.Env = append(os.Environ(), env...)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestHostRecordHasNoSerials(t *testing.T) {
	in := "runpod_pod_id: abc123xyz\nvast_container_label: C.987654\nrunpod_gpu_count: 1\n" + readFixture(t, "nvidia-smi-q.txt")
	out, err := sourceScript(t, "redact_host_record", in)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for _, secret := range []string{"1652023012345", "GPU-3f1c2b9a", "0x8a1b2c3d4e5f6071", "0xc100", "2684-300-A1-FAKE", "G002.0000.00.03", "00000000:C1:00.0", "0xC1", "abc123xyz", "C.987654"} {
		if strings.Contains(out, secret) {
			t.Errorf("host record still contains %q", secret)
		}
	}
	if !strings.Contains(out, "|   0  NVIDIA GeForce RTX 4090        On  |") {
		t.Errorf("the nvidia-smi table row was dropped instead of cleaned:\n%s", out)
	}
	for _, keep := range []string{"Product Name                          : NVIDIA GeForce RTX 4090", "Serial Number                         : (removed)", "Driver Version                            : 570.86.15", "Max                       : 16x", "Current Power Limit               : 450.00 W", "Device Id                         : 0x268410DE", "runpod_gpu_count: 1"} {
		if !strings.Contains(out, keep) {
			t.Errorf("host record lost %q:\n%s", keep, out)
		}
	}
}

// An unpack that fails partway (here a corrupt CUDA runtime archive) must
// leave no llama.cpp folder behind, so a re-run downloads again instead of
// finding a half-installed llama-bench.
func TestUnpackLlamaIsAllOrNothing(t *testing.T) {
	work := t.TempDir()
	src := t.TempDir()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(os.MkdirAll(filepath.Join(src, "llama-b1"), 0o755))
	must(os.WriteFile(filepath.Join(src, "llama-b1", "llama-bench"), []byte("#!/bin/sh\n"), 0o755))
	must(os.MkdirAll(filepath.Join(src, "cudart", "x"), 0o755))
	must(os.WriteFile(filepath.Join(src, "cudart", "x", "libcudart.so.12"), []byte("lib"), 0o644))
	tarball := filepath.Join(work, "llama.tar.gz")
	cudart := filepath.Join(work, "cudart.tar.gz")
	must(exec.Command("tar", "czf", tarball, "-C", src, "llama-b1").Run())
	must(exec.Command("tar", "czf", cudart, "-C", filepath.Join(src, "cudart"), "x").Run())
	env := []string{"WORK=" + work, "LLAMA_TAG=b1", "LLAMA_DIR=" + filepath.Join(work, "llama-b1")}

	bad := filepath.Join(work, "bad.tar.gz")
	must(os.WriteFile(bad, []byte("not a tarball"), 0o644))
	if out, err := sourceScript(t, `unpack_llama "`+tarball+`" "`+bad+`"`, "", env...); err == nil {
		t.Fatalf("unpack with a corrupt archive succeeded:\n%s", out)
	}
	if _, err := os.Stat(filepath.Join(work, "llama-b1")); !os.IsNotExist(err) {
		t.Errorf("a failed unpack left the llama.cpp folder behind (err %v)", err)
	}

	if out, err := sourceScript(t, `unpack_llama "`+tarball+`" "`+cudart+`"`, "", env...); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for _, f := range []string{"llama-bench", "libcudart.so.12"} {
		if _, err := os.Stat(filepath.Join(work, "llama-b1", f)); err != nil {
			t.Errorf("after a good unpack, %s is missing: %v", f, err)
		}
	}
	if _, err := os.Stat(filepath.Join(work, ".llama-staging")); !os.IsNotExist(err) {
		t.Errorf("staging folder left behind (err %v)", err)
	}
}

// A failed final move (here: no permission to write $LLAMA_DIR's folder) must
// fail the unpack, even when it's called as `unpack_llama … || die`, where bash
// turns set -e off inside the function (CLI #10).
func TestUnpackFailsWhenMoveFails(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can write anywhere")
	}
	work := t.TempDir()
	src := t.TempDir()
	if err := os.MkdirAll(filepath.Join(src, "llama-b1"), 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(src, "llama-b1", "llama-bench"), []byte("#!/bin/sh\n"), 0o755)
	os.MkdirAll(filepath.Join(src, "cudart", "x"), 0o755)
	os.WriteFile(filepath.Join(src, "cudart", "x", "libcudart.so.12"), []byte("lib"), 0o644)
	tarball, cudart := filepath.Join(work, "llama.tar.gz"), filepath.Join(work, "cudart.tar.gz")
	exec.Command("tar", "czf", tarball, "-C", src, "llama-b1").Run()
	exec.Command("tar", "czf", cudart, "-C", filepath.Join(src, "cudart"), "x").Run()
	locked := filepath.Join(work, "locked")
	if err := os.Mkdir(locked, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(locked, 0o755) })
	env := []string{"WORK=" + work, "LLAMA_TAG=b1", "LLAMA_DIR=" + filepath.Join(locked, "llama-b1")}
	out, err := sourceScript(t, `unpack_llama "`+tarball+`" "`+cudart+`" || exit 3`, "", env...)
	if err == nil {
		t.Fatalf("unpack reported success although the move failed:\n%s", out)
	}
}

// The host record saves the container's CPU limit next to its memory limit:
// cgroup v2's cpu.max, v1's cpu.cfs_quota_us / cpu.cfs_period_us where
// present, and the process's cgroup from /proc/self/cgroup, with container
// and pod IDs removed (a container's hostname is often its ID).
func TestHostRecordHasCPUQuota(t *testing.T) {
	const ctr = "4f1c2b9a8d7e6f5a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a"
	const pod = "0b5e9c2a-1d3f-4e6a-8b7c-9d0e1f2a3b4c"
	write := func(t *testing.T, root string, files map[string]string) {
		t.Helper()
		for p, s := range files {
			if err := os.MkdirAll(filepath.Dir(filepath.Join(root, p)), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(root, p), []byte(s), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	// LXC, LXD and systemd-nspawn name the container's cgroup after it, and
	// that name is usually the hostname: it must not be saved (review, v0.4.1).
	t.Run("hostname in the cgroup path", func(t *testing.T) {
		root := t.TempDir()
		write(t, root, map[string]string{
			"sys/fs/cgroup/cpu.max":                     "max 100000\n",
			"sys/fs/cgroup/lxc.payload.gpubox7/cpu.max": "800000 100000\n",
			"proc/self/cgroup":                          "0::/lxc.payload.gpubox7/init.scope\n",
		})
		out, err := sourceScript(t, `cgroup_limits "$ROOT" gpubox7.lab.example`, "", "ROOT="+root)
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		if strings.Contains(out, "gpubox7") {
			t.Errorf("the hostname was saved:\n%s", out)
		}
		if !strings.Contains(out, "proc_self_cgroup: 0::/lxc.payload.(host removed)/init.scope") {
			t.Errorf("the cgroup line was lost:\n%s", out)
		}
		if !strings.Contains(out, "cgroup_cpu_limit (/sys/fs/cgroup/lxc.payload.(host removed)/cpu.max): 800000 100000\n") {
			t.Errorf("the quota on the cgroup path was lost or not masked:\n%s", out)
		}
	})
	// A hostname with a run of 12 or more hex digits: the hostname is masked
	// before the ID pattern, or part of it would be left (review of #44).
	t.Run("hostname with a hex run", func(t *testing.T) {
		root := t.TempDir()
		write(t, root, map[string]string{
			"sys/fs/cgroup/lxc.payload.node-abcdef012345x/cpu.max": "800000 100000\n",
			"proc/self/cgroup": "0::/lxc.payload.node-abcdef012345x/init.scope\n",
		})
		out, err := sourceScript(t, `cgroup_limits "$ROOT" node-abcdef012345x`, "", "ROOT="+root)
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		for _, want := range []string{
			"proc_self_cgroup: 0::/lxc.payload.(host removed)/init.scope\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/lxc.payload.(host removed)/cpu.max): 800000 100000\n",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("host record lacks %q:\n%s", want, out)
			}
		}
		if strings.Contains(out, "node-") || strings.Contains(out, "id removed") {
			t.Errorf("part of the hostname was saved:\n%s", out)
		}
	})
	// systemd-nspawn's cgroup is the systemd-escaped machine name ("-" is
	// "\x2d"), so the escaped hostname is masked too, in full and before its
	// first dot (review of #44).
	t.Run("systemd-escaped hostname in the cgroup path", func(t *testing.T) {
		for _, c := range []struct{ host, name string }{
			{"gpu-box", "gpu-box"},
			{"gpu-box.lab.example", "gpu-box.lab.example"},
			{"gpu-box.lab.example", "gpu-box"},
		} {
			host, esc := c.host, strings.ReplaceAll(c.name, "-", `\x2d`)
			root := t.TempDir()
			write(t, root, map[string]string{
				"sys/fs/cgroup/machine.slice/machine-" + esc + ".scope/cpu.max": "800000 100000\n",
				"proc/self/cgroup": "0::/machine.slice/machine-" + esc + ".scope\n",
			})
			out, err := sourceScript(t, `cgroup_limits "$ROOT" "$HOST"`, "", "ROOT="+root, "HOST="+host)
			if err != nil {
				t.Fatalf("%v\n%s", err, out)
			}
			for _, want := range []string{
				"proc_self_cgroup: 0::/machine.slice/machine-(host removed).scope\n",
				"cgroup_cpu_limit (/sys/fs/cgroup/machine.slice/machine-(host removed).scope/cpu.max): 800000 100000\n",
			} {
				if !strings.Contains(out, want) {
					t.Errorf("host %s: host record lacks %q:\n%s", host, want, out)
				}
			}
			if strings.Contains(out, "gpu") || strings.Contains(out, "box") {
				t.Errorf("host %s: the hostname was saved:\n%s", host, out)
			}
		}
	})
	// A cgroup path that is not absolute or goes up with ".." (a cgroup
	// outside the namespace's root) reads no cpu.max: without the guards
	// these would read files outside /sys/fs/cgroup (and a relative path
	// would never reach the root, so cgroup_levels would loop until
	// sourceScript's timeout) (review of #44).
	t.Run("cgroup path outside the cgroup root", func(t *testing.T) {
		for _, line := range []string{"0::/../x", "0::x/y"} {
			root := t.TempDir()
			write(t, root, map[string]string{
				"sys/fs/cgroup/cpu.max":    "max 100000\n",
				"sys/fs/x/cpu.max":         "111111 100000\n",
				"sys/fs/cpu.max":           "222222 100000\n",
				"sys/fs/cgroupx/y/cpu.max": "333333 100000\n",
				"proc/self/cgroup":         line + "\n",
			})
			out, err := sourceScript(t, `cgroup_limits "$ROOT" box`, "", "ROOT="+root)
			if err != nil {
				t.Fatalf("%s: %v\n%s", line, err, out)
			}
			for _, v := range []string{"111111", "222222", "333333"} {
				if strings.Contains(out, v) {
					t.Errorf("%s: read a cpu.max outside /sys/fs/cgroup (%s):\n%s", line, v, out)
				}
			}
		}
	})
	// A cgroup v2 container sharing the host's cgroup namespace: the root
	// says max, and the quota is on the container's own cgroup, whose path
	// holds the pod and container IDs (review, v0.4.1).
	t.Run("cgroup v2, quota on the cgroup path", func(t *testing.T) {
		root := t.TempDir()
		path := "/kubepods/pod" + pod + "/" + ctr
		write(t, root, map[string]string{
			"sys/fs/cgroup/cpu.max":             "max 100000\n",
			"sys/fs/cgroup/kubepods/cpu.max":    "max 100000\n",
			"sys/fs/cgroup" + path + "/cpu.max": "400000 100000\n",
			"sys/fs/cgroup/elsewhere/cpu.max":   "100000 100000\n",
			"proc/self/cgroup":                  "0::" + path + "\n",
		})
		out, err := sourceScript(t, `cgroup_limits "$ROOT" box`, "", "ROOT="+root)
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		for _, want := range []string{
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu.max): max 100000\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/kubepods/pod(id removed)/(id removed)/cpu.max): 400000 100000\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/kubepods/cpu.max): max 100000\n",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("host record lacks %q:\n%s", want, out)
			}
		}
		// The pod's level has no cpu.max: no line for it.
		if strings.Contains(out, "pod(id removed)/cpu.max") {
			t.Errorf("host record has a line for a missing cpu.max:\n%s", out)
		}
		for _, secret := range []string{ctr[:12], pod[:8], root, "elsewhere"} {
			if strings.Contains(out, secret) {
				t.Errorf("host record contains %q:\n%s", secret, out)
			}
		}
	})
	t.Run("cgroup v2", func(t *testing.T) {
		root := t.TempDir()
		write(t, root, map[string]string{
			"sys/fs/cgroup/memory.max": "85899345920\n",
			"sys/fs/cgroup/cpu.max":    "1360000 100000\n",
			"proc/self/cgroup":         "0::/\n",
		})
		out, err := sourceScript(t, `cgroup_limits "$ROOT"`, "", "ROOT="+root)
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		for _, want := range []string{
			"cgroup_memory_limit (/sys/fs/cgroup/memory.max): 85899345920\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu.max): 1360000 100000\n",
			"proc_self_cgroup: 0::/\n",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("host record lacks %q:\n%s", want, out)
			}
		}
		if strings.Contains(out, root) || strings.Contains(out, "cfs_") {
			t.Errorf("want real paths and no v1 lines:\n%s", out)
		}
	})
	t.Run("cgroup v1, with IDs in the path", func(t *testing.T) {
		root := t.TempDir()
		path := "/kubepods/burstable/pod" + pod + "/" + ctr
		write(t, root, map[string]string{
			"sys/fs/cgroup/memory/memory.limit_in_bytes":              "85899345920\n",
			"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us":              "2720000\n",
			"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us":             "100000\n",
			"sys/fs/cgroup/cpu,cpuacct" + path + "/cpu.cfs_quota_us":  "400000\n",
			"sys/fs/cgroup/cpu,cpuacct" + path + "/cpu.cfs_period_us": "100000\n",
			"proc/self/cgroup": "12:memory:" + path + "\n4:cpu,cpuacct:" + path + "\n1:name=systemd:" + path + "\n",
		})
		out, err := sourceScript(t, `cgroup_limits "$ROOT"`, "", "ROOT="+root)
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		for _, want := range []string{
			"cgroup_memory_limit (/sys/fs/cgroup/memory/memory.limit_in_bytes): 85899345920\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us): 2720000\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us): 100000\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu,cpuacct/kubepods/burstable/pod(id removed)/(id removed)/cpu.cfs_quota_us): 400000\n",
			"cgroup_cpu_limit (/sys/fs/cgroup/cpu,cpuacct/kubepods/burstable/pod(id removed)/(id removed)/cpu.cfs_period_us): 100000\n",
			"proc_self_cgroup: 4:cpu,cpuacct:/kubepods/burstable/pod(id removed)/(id removed)\n",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("host record lacks %q:\n%s", want, out)
			}
		}
		for _, secret := range []string{ctr[:12], pod[:8], root} {
			if strings.Contains(out, secret) {
				t.Errorf("host record contains %q:\n%s", secret, out)
			}
		}
		if strings.Contains(out, "memory:") || strings.Contains(out, "name=systemd") {
			t.Errorf("want only the cpu controller's cgroup line:\n%s", out)
		}
	})
	t.Run("nothing readable", func(t *testing.T) {
		out, err := sourceScript(t, `set -e; cgroup_limits "$ROOT"; echo done`, "", "ROOT="+t.TempDir())
		if err != nil || strings.TrimSpace(out) != "done" {
			t.Errorf("want no lines and no failure, got %v:\n%s", err, out)
		}
	})
}
