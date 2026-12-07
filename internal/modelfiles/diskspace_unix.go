//go:build darwin || linux

package modelfiles

import (
	"fmt"
	"syscall"
)

// CheckDiskSpace returns an error if dir's filesystem has less than need bytes free.
func CheckDiskSpace(dir string, need int64) error {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return nil // can't tell; let the download report any real error
	}
	free := int64(st.Bavail) * int64(st.Bsize)
	if free < need {
		return fmt.Errorf("not enough disk space in %s: %.1f GB needed, %.1f GB free", dir, float64(need)/1e9, float64(free)/1e9)
	}
	return nil
}
