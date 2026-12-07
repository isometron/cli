//go:build !darwin && !linux

package modelfiles

// CheckDiskSpace is not implemented on this operating system.
func CheckDiskSpace(dir string, need int64) error { return nil }
