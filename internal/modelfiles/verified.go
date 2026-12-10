package modelfiles

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
)

// The verification cache records files already hashed, keyed by absolute
// path, so multi-gigabyte files are not re-hashed on every run.
type verifiedEntry struct {
	Size      int64  `json:"size"`
	MtimeUnix int64  `json:"mtime_unix"`
	SHA256    string `json:"sha256"`
}

func verifiedPath() string { return filepath.Join(CacheDir(), "verified.json") }

func loadVerified() map[string]verifiedEntry {
	m := map[string]verifiedEntry{}
	if b, err := os.ReadFile(verifiedPath()); err == nil {
		_ = json.Unmarshal(b, &m) // a corrupt cache just means re-hashing
	}
	return m
}

func saveVerified(m map[string]verifiedEntry) {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return
	}
	if err := os.MkdirAll(CacheDir(), 0o755); err != nil {
		return
	}
	tmp := verifiedPath() + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		os.Rename(tmp, verifiedPath())
	}
}

func remembered(path, sha string) bool {
	abs, st, ok := statAbs(path)
	if !ok {
		return false
	}
	e, found := loadVerified()[abs]
	return found && e.SHA256 == sha && e.Size == st.Size() && e.MtimeUnix == st.ModTime().Unix()
}

func remember(path, sha string) {
	abs, st, ok := statAbs(path)
	if !ok {
		return
	}
	m := loadVerified()
	m[abs] = verifiedEntry{Size: st.Size(), MtimeUnix: st.ModTime().Unix(), SHA256: sha}
	saveVerified(m)
}

func forget(path string) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return
	}
	m := loadVerified()
	delete(m, abs)
	saveVerified(m)
}

func statAbs(path string) (string, os.FileInfo, bool) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", nil, false
	}
	st, err := os.Stat(abs)
	if err != nil {
		return "", nil, false
	}
	return abs, st, true
}

func asMismatch(err error, target **HashMismatchError) bool { return errors.As(err, target) }
