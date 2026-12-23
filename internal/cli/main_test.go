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
func TestMain(m *testing.M) {
	os.Setenv("HTTPS_PROXY", "http://127.0.0.1:1")
	os.Exit(m.Run())
}
