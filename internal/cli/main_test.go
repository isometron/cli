package cli

import (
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
	os.Setenv("ISOMETRON_TOKEN", "")
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}
