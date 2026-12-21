package bench

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// sourceScript runs body in bash after loading rented-gpu.sh's functions
// (ISOMETRON_SOURCE_ONLY makes it stop before doing anything).
func sourceScript(t *testing.T, body string, stdin string, env ...string) (string, error) {
	t.Helper()
	script, _ := filepath.Abs("../../scripts/rented-gpu.sh")
	cmd := exec.Command("bash", "-c", `ISOMETRON_SOURCE_ONLY=1 . "$0" && `+body, script)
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
