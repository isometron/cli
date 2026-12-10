//go:build !darwin && !linux

package modelfiles

// FreeBytes is not implemented on this operating system.
func FreeBytes(dir string) (int64, bool) { return 0, false }

// CheckDiskSpace is not implemented on this operating system.
func CheckDiskSpace(dir string, need int64) error { return nil }
