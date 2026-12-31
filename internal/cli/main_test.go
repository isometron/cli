package cli

import (
	"context"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/sensors"

	"github.com/isometron/cli/internal/procs"
	"os"
	"testing"
)

// TestMain blocks real downloads for the whole package before any test runs.
// Go reads the proxy settings once, at the first request, so setting
// HTTPS_PROXY later in a test (as noNetwork does) only works if no earlier
// test has made a request. Every fake server in these tests is plain http://,
// which this doesn't affect.
//
// It also gives the tests an empty config folder and no ISOMETRON_TOKEN, so a
// developer's real sign-in can never be read or sent.
func TestMain(m *testing.M) {
	os.Setenv("HTTPS_PROXY", "http://127.0.0.1:1")
	dir, err := os.MkdirTemp("", "isometron-cli-test-config-")
	if err != nil {
		panic(err)
	}
	os.Setenv("XDG_CONFIG_HOME", dir)
	// No developer credentials or platform address reach the tests.
	os.Setenv("ISOMETRON_TOKEN", "")
	os.Setenv("ISOMETRON_ADMIN_KEY", "")
	os.Setenv("ISOMETRON_API_URL", "")
	// Never ask a real Ollama or LM Studio on the developer's machine; tests that
	// care choose the answer.
	servingCheck = func(context.Context, string) procs.State { return procs.Unknown }
	// No test waits through a real 60-second cool-down; tests that care set it.
	bench.Sleep = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }
	// No real nvidia-smi, ioreg or vcgencmd: the tests' machine has no sensors.
	readSensors = func(context.Context) []sensors.Reading { return []sensors.Reading{} }
	// The sustained test is one run, not 10 minutes.
	bench.SustainedDuration = 0
	// Run in a scratch folder, so anything a test writes to a relative path
	// (run's default isometron-results/) never lands in the source tree.
	pkg, _ := os.Getwd()
	work, err := os.MkdirTemp("", "isometron-cli-test-work-")
	if err != nil {
		panic(err)
	}
	os.Chdir(work)
	code := m.Run()
	os.Chdir(pkg)
	os.RemoveAll(dir)
	os.RemoveAll(work)
	if _, err := os.Stat("isometron-results"); err == nil {
		println("FAIL: internal/cli/isometron-results exists: test output was written into the source tree")
		code = 1
	}
	os.Exit(code)
}
