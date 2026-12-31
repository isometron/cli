package sensors

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// fakeCommands makes run answer each command line from a testdata file;
// any other command fails as if it weren't installed.
func fakeCommands(t *testing.T, outputs map[string]string) {
	t.Helper()
	old := run
	run = func(_ context.Context, name string, args ...string) ([]byte, error) {
		file, ok := outputs[strings.Join(append([]string{name}, args...), " ")]
		if !ok {
			return nil, errors.New("exec: not found")
		}
		return os.ReadFile(filepath.Join("testdata", file))
	}
	t.Cleanup(func() { run = old })
}

const (
	nvidiaQuery          = "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv"
	nvidiaEventQuery     = "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks_event_reasons.active --format=csv"
	nvidiaPowerTempQuery = "nvidia-smi --query-gpu=power.draw,temperature.gpu --format=csv"
)

func find(rs []Reading, device, name string) (Reading, bool) {
	for _, r := range rs {
		if r.Device == device && r.Name == name {
			return r, true
		}
	}
	return Reading{}, false
}

func TestNvidiaReadings(t *testing.T) {
	fakeCommands(t, map[string]string{nvidiaQuery: "nvidia-smi-2gpus.csv"})
	rs := Read(context.Background())
	want := []Reading{
		{Device: "GPU 0", Name: "power", Value: 287.41, Unit: "W", Scope: ScopeGPUCard},
		{Device: "GPU 0", Name: "temperature", Value: 64, Unit: "C", Scope: ScopeGPUCard},
		{Device: "GPU 0", Name: "throttle_reasons", Value: 0, Unit: "bitmask", Scope: ScopeGPUCard},
		// GPU 1 reports no power ([N/A]): left out, not recorded as 0.
		{Device: "GPU 1", Name: "temperature", Value: 41, Unit: "C", Scope: ScopeGPUCard},
		{Device: "GPU 1", Name: "throttle_reasons", Value: 4, Unit: "bitmask", Scope: ScopeGPUCard},
	}
	if len(rs) != len(want) {
		t.Fatalf("readings = %+v, want %+v", rs, want)
	}
	for i := range want {
		if rs[i] != want[i] {
			t.Errorf("reading %d = %+v, want %+v", i, rs[i], want[i])
		}
	}
}

// Drivers 595 (A100) and 620 (RTX 5060 Ti) accept the throttle field and
// print its header under the newer name; only the first header is checked.
func TestNvidiaEventHeader(t *testing.T) {
	fakeCommands(t, map[string]string{nvidiaQuery: "nvidia-smi-event-header.csv"})
	rs := Read(context.Background())
	if r, ok := find(rs, "GPU 0", "throttle_reasons"); len(rs) != 3 || !ok || r.Value != 1 {
		t.Errorf("readings = %+v, want power, temperature and throttle reasons 1", rs)
	}
}

// A driver that rejects clocks_throttle_reasons.active (a future one, after
// the rename) is asked for clocks_event_reasons.active instead.
func TestNvidiaFallsBackToEventReasons(t *testing.T) {
	fakeCommands(t, map[string]string{nvidiaEventQuery: "nvidia-smi-event-header.csv"})
	rs := Read(context.Background())
	want := []Reading{
		{Device: "GPU 0", Name: "power", Value: 61.27, Unit: "W", Scope: ScopeGPUCard},
		{Device: "GPU 0", Name: "temperature", Value: 35, Unit: "C", Scope: ScopeGPUCard},
		{Device: "GPU 0", Name: "throttle_reasons", Value: 1, Unit: "bitmask", Scope: ScopeGPUCard},
	}
	if !slices.Equal(rs, want) {
		t.Errorf("readings = %+v, want %+v", rs, want)
	}
}

// A driver that rejects both throttle fields still gives power and
// temperature.
func TestNvidiaFallsBackToPowerAndTemperature(t *testing.T) {
	fakeCommands(t, map[string]string{nvidiaPowerTempQuery: "nvidia-smi-2gpus-power-temp.csv"})
	rs := Read(context.Background())
	want := []Reading{
		{Device: "GPU 0", Name: "power", Value: 287.41, Unit: "W", Scope: ScopeGPUCard},
		{Device: "GPU 0", Name: "temperature", Value: 64, Unit: "C", Scope: ScopeGPUCard},
		{Device: "GPU 1", Name: "temperature", Value: 41, Unit: "C", Scope: ScopeGPUCard},
	}
	if !slices.Equal(rs, want) {
		t.Errorf("readings = %+v, want %+v", rs, want)
	}
}

// A MacBook on its adapter reports the whole computer's input power.
func TestMacPowerOnAC(t *testing.T) {
	fakeCommands(t, map[string]string{"ioreg -rw0 -c AppleSmartBattery": "ioreg-ac.txt"})
	rs := Read(context.Background())
	if len(rs) != 1 || rs[0] != (Reading{Name: "power", Value: 6.385, Unit: "W", Scope: ScopeWholeComputer}) {
		t.Errorf("readings = %+v, want whole-computer power 6.385 W", rs)
	}
}

// On battery, SystemPowerIn isn't the computer's draw: nothing is recorded.
func TestMacOnBatteryNoPower(t *testing.T) {
	fakeCommands(t, map[string]string{"ioreg -rw0 -c AppleSmartBattery": "ioreg-battery.txt"})
	if rs := Read(context.Background()); len(rs) != 0 {
		t.Errorf("readings on battery = %+v, want none", rs)
	}
}

func TestPiReadings(t *testing.T) {
	fakeCommands(t, map[string]string{
		"vcgencmd measure_temp":  "vcgencmd-measure_temp.txt",
		"vcgencmd get_throttled": "vcgencmd-get_throttled.txt",
		"vcgencmd pmic_read_adc": "vcgencmd-pmic_read_adc.txt",
	})
	rs := Read(context.Background())
	if r, ok := find(rs, "", "temperature"); !ok || r != (Reading{Name: "temperature", Value: 58.2, Unit: "C", Scope: ScopeChip}) {
		t.Errorf("temperature = %+v (found %v)", r, ok)
	}
	if r, ok := find(rs, "", "throttled"); !ok || r != (Reading{Name: "throttled", Value: 0x50000, Unit: "bitmask", Scope: ScopeBoard}) {
		t.Errorf("throttled = %+v (found %v)", r, ok)
	}
	// Board power: the sum of current × voltage over the PMIC's rails.
	r, ok := find(rs, "", "power")
	if !ok || r.Unit != "W" || r.Scope != ScopeBoard || math.Abs(r.Value-3.4993) > 0.001 {
		t.Errorf("power = %+v (found %v), want ~3.499 W on the board", r, ok)
	}
	if len(rs) != 3 {
		t.Errorf("readings = %+v, want 3", rs)
	}
}

// Review focus 2: no readable sensors (a Mac mini, a VM) gives an empty,
// non-nil list, never zeros.
func TestNoSensorsRecordsNotAvailable(t *testing.T) {
	fakeCommands(t, nil)
	rs := Read(context.Background())
	if rs == nil || len(rs) != 0 {
		t.Errorf("readings = %#v, want an empty list", rs)
	}
	// A command that runs but prints something unexpected adds nothing either.
	fakeCommands(t, map[string]string{nvidiaQuery: "README.md", "vcgencmd measure_temp": "README.md", "ioreg -rw0 -c AppleSmartBattery": "README.md"})
	if rs := Read(context.Background()); len(rs) != 0 {
		t.Errorf("readings from unexpected output = %+v, want none", rs)
	}
}

// Only a rejected query is retried: a missing or hung nvidia-smi is asked once.
func TestNvidiaNoRetryWhenMissingOrHung(t *testing.T) {
	old := run
	t.Cleanup(func() { run = old })
	for name, fail := range map[string]error{
		"missing": exec.ErrNotFound,
		"hung":    fmt.Errorf("nvidia-smi: %w", context.DeadlineExceeded),
	} {
		calls := 0
		run = func(_ context.Context, cmd string, _ ...string) ([]byte, error) {
			if cmd == "nvidia-smi" {
				calls++
			}
			return nil, fail
		}
		if rs := nvidia(context.Background()); rs != nil || calls != 1 {
			t.Errorf("%s: %d calls, readings %+v; want 1 call and none", name, calls, rs)
		}
	}
}
