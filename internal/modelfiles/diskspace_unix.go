//go:build darwin || linux

package modelfiles

import (
	"fmt"
	"path/filepath"
	"syscall"
)

// FreeBytes returns the free space on the filesystem holding dir. If dir
// doesn't exist yet, it measures the nearest existing parent.
func FreeBytes(dir string) (int64, bool) {
	for d := filepath.Clean(dir); ; d = filepath.Dir(d) {
		var st syscall.Statfs_t
		if syscall.Statfs(d, &st) == nil {
			return int64(st.Bavail) * int64(st.Bsize), true
		}
		if parent := filepath.Dir(d); parent == d {
			return 0, false
		}
	}
}

// CheckDiskSpace returns an error if dir's filesystem has less than need bytes free.
func CheckDiskSpace(dir string, need int64) error {
	free, ok := FreeBytes(dir)
	if !ok {
		return nil // can't tell; let the download report any real error
	}
	if free < need {
		return fmt.Errorf("not enough disk space in %s: %.1f GB needed, %.1f GB free", dir, float64(need)/1e9, float64(free)/1e9)
	}
	return nil
}
