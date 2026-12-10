// Package modelfiles finds, downloads and verifies the pinned model files.
package modelfiles

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/isometron/cli/internal/spec"
)

// HashMismatchError means a file's SHA-256 differs from the spec.
type HashMismatchError struct {
	Path, Want, Got string
}

func (e *HashMismatchError) Error() string {
	return fmt.Sprintf("%s does not match the spec: SHA-256 is %s, want %s", e.Path, e.Got, e.Want)
}

// CacheDir is $XDG_CACHE_HOME/isometron, or ~/.cache/isometron.
func CacheDir() string {
	if d := os.Getenv("XDG_CACHE_HOME"); d != "" {
		return filepath.Join(d, "isometron")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return filepath.Join(os.TempDir(), "isometron")
	}
	return filepath.Join(home, ".cache", "isometron")
}

func modelsCacheDir() string { return filepath.Join(CacheDir(), "models") }

// Locate finds a verified copy of the model's file: first in modelsDir (if
// set), then in the cache. ok is false (with a nil error) when no copy exists.
// A file in modelsDir that fails verification is reported as a
// *HashMismatchError and left untouched; a corrupt file in the cache is
// removed so it can be downloaded again.
func Locate(m spec.Model, modelsDir string) (path string, ok bool, err error) {
	if modelsDir != "" {
		p := filepath.Join(modelsDir, m.GGUF.File)
		if exists(p) {
			if err := verify(p, m.GGUF.SHA256); err != nil {
				return "", false, err
			}
			return p, true, nil
		}
	}
	p := filepath.Join(modelsCacheDir(), m.GGUF.File)
	if !exists(p) {
		return "", false, nil
	}
	if err := verify(p, m.GGUF.SHA256); err != nil {
		var hm *HashMismatchError
		if asMismatch(err, &hm) {
			os.Remove(p)
			forget(p)
			return "", false, nil
		}
		return "", false, err
	}
	return p, true, nil
}

// hashFile computes a file's SHA-256. A variable so tests can count calls.
var hashFile = func(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// verify checks path against want, using the verification cache to skip
// re-hashing a file whose size and modification time are unchanged.
func verify(path, want string) error {
	if remembered(path, want) {
		return nil
	}
	got, err := hashFile(path)
	if err != nil {
		return err
	}
	if got != want {
		return &HashMismatchError{Path: path, Want: want, Got: got}
	}
	remember(path, want)
	return nil
}

func exists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.Mode().IsRegular()
}

// IsCached reports, without hashing, whether a previously verified copy of the
// model's file exists in modelsDir or the cache.
func IsCached(m spec.Model, modelsDir string) bool {
	candidates := []string{filepath.Join(modelsCacheDir(), m.GGUF.File)}
	if modelsDir != "" {
		candidates = append([]string{filepath.Join(modelsDir, m.GGUF.File)}, candidates...)
	}
	for _, p := range candidates {
		if exists(p) && remembered(p, m.GGUF.SHA256) {
			return true
		}
	}
	return false
}

// ModelsCacheDir is where downloaded model files are kept.
func ModelsCacheDir() string { return modelsCacheDir() }

// DownloadSize returns how many bytes still need downloading for models that
// have no verified copy yet, counting partial downloads already on disk.
func DownloadSize(models []spec.Model, modelsDir string) int64 {
	var total int64
	for _, m := range models {
		if IsCached(m, modelsDir) {
			continue
		}
		need := m.GGUF.SizeBytes
		if st, err := os.Stat(filepath.Join(modelsCacheDir(), m.GGUF.File+".part")); err == nil && st.Size() <= need {
			need -= st.Size()
		}
		total += need
	}
	return total
}
