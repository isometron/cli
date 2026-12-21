package hw

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fixture(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestParseNvidiaSMITwoGPUs(t *testing.T) {
	gpus, driver, err := ParseNvidiaSMI(fixture(t, "nvidia-smi-query-2x3090.csv"))
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 2 {
		t.Fatalf("got %d GPUs, want 2", len(gpus))
	}
	for i, g := range gpus {
		if g.Name != "NVIDIA GeForce RTX 3090" || g.MemoryBytes != 25769803776 {
			t.Errorf("gpu %d = %+v, want RTX 3090 with 25769803776 bytes", i, g)
		}
	}
	if driver != "570.86.15" {
		t.Errorf("driver = %q, want 570.86.15", driver)
	}
}

// Captured on a RunPod RTX 4090 pod (2026-12-08).
func TestParseNvidiaSMIRunPod4090(t *testing.T) {
	gpus, driver, err := ParseNvidiaSMI(fixture(t, "nvidia-smi-query-4090.csv"))
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 1 || gpus[0].Name != "NVIDIA GeForce RTX 4090" || gpus[0].MemoryBytes != 25757220864 {
		t.Errorf("gpus = %+v, want one RTX 4090 with 25757220864 bytes", gpus)
	}
	if driver != "595.112.07" {
		t.Errorf("driver = %q, want 595.112.07", driver)
	}
}

func TestParseNvidiaSMIRejectsGarbage(t *testing.T) {
	if _, _, err := ParseNvidiaSMI("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."); err == nil {
		t.Error("want an error for unparseable nvidia-smi output")
	}
}

func TestParseCUDAVersion(t *testing.T) {
	// Real nvidia-smi output from a RunPod RTX 4090 pod (2026-12-08).
	if got := ParseCUDAVersion(fixture(t, "nvidia-smi-header.txt")); got != "13.2" {
		t.Errorf("CUDA version = %q, want 13.2", got)
	}
	if got := ParseCUDAVersion("no version here"); got != "" {
		t.Errorf("CUDA version = %q, want empty", got)
	}
}

func TestParseMeminfo(t *testing.T) {
	if got := ParseMeminfo(fixture(t, "meminfo.txt")); got != 16643567616 {
		t.Errorf("RAM = %d, want 16643567616", got)
	}
}

func TestParseCPUInfoX86(t *testing.T) {
	if got := ParseCPUInfo(fixture(t, "cpuinfo-x86.txt")); got != "AMD EPYC 7742 64-Core Processor" {
		t.Errorf("CPU = %q", got)
	}
}

func TestParseCPUInfoARMNeverReturnsSerial(t *testing.T) {
	got := ParseCPUInfo(fixture(t, "cpuinfo-arm.txt"))
	if got != "Raspberry Pi 5 Model B Rev 1.1" {
		t.Errorf("CPU = %q, want the Model line", got)
	}
	if strings.Contains(got, "0000000000000000") {
		t.Error("CPU string contains the serial number")
	}
}

func TestParseOSRelease(t *testing.T) {
	name, version := ParseOSRelease(fixture(t, "os-release.txt"))
	if name != "Ubuntu" || version != "24.04" {
		t.Errorf("os-release = %q %q, want Ubuntu 24.04", name, version)
	}
}

func TestParseSysctl(t *testing.T) {
	cpu, mem, err := ParseSysctl(fixture(t, "darwin-sysctl.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if cpu != "Apple M4" || mem != 17179869184 {
		t.Errorf("sysctl = %q %d, want Apple M4 17179869184", cpu, mem)
	}
}

func TestParseSwVers(t *testing.T) {
	if got := ParseSwVers(fixture(t, "darwin-sw_vers.txt")); got != "26.6.2" {
		t.Errorf("macOS version = %q, want 26.6.2", got)
	}
}

func TestSummary(t *testing.T) {
	tests := []struct {
		name string
		m    Machine
		want string
	}{
		{"apple", Machine{CPU: "Apple M4", AppleChip: "Apple M4", RAMBytes: 17179869184}, "Apple M4 (16 GB)"},
		{"two 3090s", Machine{GPUs: []GPU{{"NVIDIA GeForce RTX 3090", 25769803776}, {"NVIDIA GeForce RTX 3090", 25769803776}}}, "2x NVIDIA GeForce RTX 3090 (24 GB each)"},
		{"one 4090", Machine{GPUs: []GPU{{"NVIDIA GeForce RTX 4090", 25757220864}}}, "NVIDIA GeForce RTX 4090 (24 GB)"},
		{"cpu only", Machine{CPU: "AMD EPYC 7742 64-Core Processor", RAMBytes: 17179869184}, "AMD EPYC 7742 64-Core Processor (16 GB, CPU)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.m.Summary(); got != tt.want {
				t.Errorf("Summary() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestParseCgroupMemoryLimit(t *testing.T) {
	cases := []struct {
		in     string
		want   int64
		wantOK bool
	}{
		{"60999999488\n", 60999999488, true}, // RunPod pod, cgroup v1 (2026-12-08)
		{"max\n", 0, false},                  // cgroup v2, no limit
		{"9223372036854771712\n", 0, false},  // cgroup v1, no limit
		{"", 0, false},
		{"garbage", 0, false},
	}
	for _, c := range cases {
		got, ok := ParseCgroupMemoryLimit(c.in)
		if got != c.want || ok != c.wantOK {
			t.Errorf("ParseCgroupMemoryLimit(%q) = %d, %v; want %d, %v", c.in, got, ok, c.want, c.wantOK)
		}
	}
}

func TestEffectiveRAMUsesSmallerContainerLimit(t *testing.T) {
	const host = 134156652544
	if got := EffectiveRAM(host, 60999999488, true); got != 60999999488 {
		t.Errorf("limited container: got %d, want the 60999999488 limit", got)
	}
	if got := EffectiveRAM(host, 0, false); got != host {
		t.Errorf("no limit: got %d, want host RAM", got)
	}
	if got := EffectiveRAM(host, 2*host, true); got != host {
		t.Errorf("limit above host RAM: got %d, want host RAM", got)
	}
}

func TestParseDeviceTreeModel(t *testing.T) {
	real, err := os.ReadFile("testdata/devicetree-model-pi5.bin")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		in   []byte
		want string
	}{
		{"real Pi 5 (NUL-terminated)", real, "Raspberry Pi 5 Model B Rev 1.1"},
		{"trailing whitespace", []byte("Raspberry Pi 4 Model B Rev 1.5\n"), "Raspberry Pi 4 Model B Rev 1.5"},
		{"empty", nil, ""},
	}
	for _, c := range cases {
		if got := ParseDeviceTreeModel(c.in); got != c.want {
			t.Errorf("%s: ParseDeviceTreeModel = %q, want %q", c.name, got, c.want)
		}
	}
}

// A real Raspberry Pi 5 (8 GB, Raspberry Pi OS on Debian 13) from its own files.
func TestRaspberryPi5FromRealFiles(t *testing.T) {
	model, err := os.ReadFile("testdata/devicetree-model-pi5.bin")
	if err != nil {
		t.Fatal(err)
	}
	m := Machine{
		OSFamily: "linux",
		RAMBytes: ParseMeminfo(fixture(t, "meminfo-pi5.txt")),
		CPU:      ParseCPUInfo(fixture(t, "cpuinfo-arm.txt")),
		Board:    ParseDeviceTreeModel(model),
	}
	m.OS, m.OSVersion = ParseOSRelease(fixture(t, "os-release-pi5.txt"))
	if m.OS != "Debian GNU/Linux" || m.OSVersion != "13" {
		t.Errorf("os-release = %q %q, want Debian GNU/Linux 13", m.OS, m.OSVersion)
	}
	if got, want := m.Summary(), "Raspberry Pi 5 Model B Rev 1.1 (8 GB, CPU)"; got != want {
		t.Errorf("Summary() = %q, want %q", got, want)
	}
}

// Some ARM VMs list no CPU name in /proc/cpuinfo; the result schema needs one.
func TestCPUNameFallbacks(t *testing.T) {
	vm := fixture(t, "cpuinfo-vm-arm.txt")
	if got := CPUName(fixture(t, "cpuinfo-x86.txt"), "", "amd64"); got == "" || strings.HasPrefix(got, "unknown") {
		t.Errorf("cpuinfo name not used: %q", got)
	}
	lscpu := "Architecture:          aarch64\nVendor ID:             ARM\nModel name:            Neoverse-N1\n"
	if got := CPUName(vm, lscpu, "arm64"); got != "Neoverse-N1" {
		t.Errorf("lscpu: %q", got)
	}
	if got := CPUName(vm, "Model name:            -\n", "arm64"); got != "unknown arm64 CPU" {
		t.Errorf("lscpu placeholder: %q", got)
	}
	if got := CPUName(vm, "", "arm64"); got != "unknown arm64 CPU" {
		t.Errorf("fallback: %q", got)
	}
}
