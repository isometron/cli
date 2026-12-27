//go:build unix

package submit

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// A folder that can't be read says why, not "is a folder".
func TestCheckFileUnreadableFolder(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read any folder")
	}
	dir := filepath.Join(t.TempDir(), "results")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	write(t, dir, "a.json", []byte("{}"))
	if err := os.Chmod(dir, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(dir, 0o755) })
	if got := ExpandPaths([]string{dir}); !slices.Equal(got, []string{dir}) {
		t.Errorf("ExpandPaths = %q, want the folder kept for CheckFile", got)
	}
	_, err := CheckFile(dir)
	if err == nil || !strings.Contains(err.Error(), "permission denied") {
		t.Errorf("CheckFile = %v, want the read error (permission denied)", err)
	}
}
