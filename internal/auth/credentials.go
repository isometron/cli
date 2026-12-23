// Package auth keeps the user's sign-ins (one per platform address) and runs
// GitHub's device flow. Nothing here prints; the commands do.
package auth

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Credential is one platform sign-in. Token is an Isometron API token (iso_…);
// it is never printed.
type Credential struct {
	Token   string    `json:"token"`
	Login   string    `json:"login"`
	SavedAt time.Time `json:"saved_at"`
}

type file struct {
	Version   int                   `json:"version"`
	Platforms map[string]Credential `json:"platforms"`
}

// Path is the credentials file: $XDG_CONFIG_HOME/isometron/credentials.json,
// or ~/.config/isometron/credentials.json.
func Path() string {
	if d := os.Getenv("XDG_CONFIG_HOME"); d != "" {
		return filepath.Join(d, "isometron", "credentials.json")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		home = "."
	}
	return filepath.Join(home, ".config", "isometron", "credentials.json")
}

// NormalizeURL is how a platform address is keyed: scheme and host in lower
// case, no trailing slash, so one platform written two ways is one entry.
func NormalizeURL(raw string) string {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Host == "" {
		return strings.TrimRight(strings.ToLower(strings.TrimSpace(raw)), "/")
	}
	u.Scheme = strings.ToLower(u.Scheme)
	u.Host = strings.ToLower(u.Host)
	u.Path = strings.TrimRight(u.Path, "/")
	return u.String()
}

// read returns the file's contents; a missing file is empty, not an error.
// A file others can read, or one that isn't valid JSON, is refused.
func read() (file, error) {
	f := file{Version: 1, Platforms: map[string]Credential{}}
	path := Path()
	st, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return f, nil
	}
	if err != nil {
		return f, err
	}
	if st.Mode().Perm()&0o077 != 0 {
		return f, fmt.Errorf("%s can be read by other users, so it isn't used. Run: chmod 600 %s", path, path)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return f, err
	}
	if err := json.Unmarshal(b, &f); err != nil {
		return f, fmt.Errorf("%s isn't valid JSON, so it isn't used or changed. Fix or remove it, then sign in again", path)
	}
	if f.Platforms == nil {
		f.Platforms = map[string]Credential{}
	}
	return f, nil
}

// write saves f atomically: a private temporary file in the same folder,
// renamed over the old one, so an interrupted write never leaves half a file.
func write(f file) error {
	path := Path()
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".credentials-*.json")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // a no-op once renamed
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(append(b, '\n')); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// Load returns the sign-in for a platform; ok is false when there is none.
func Load(addr string) (Credential, bool, error) {
	f, err := read()
	if err != nil {
		return Credential{}, false, err
	}
	c, ok := f.Platforms[NormalizeURL(addr)]
	return c, ok, nil
}

// Save stores the sign-in for a platform, replacing any earlier one.
func Save(addr string, c Credential) error {
	f, err := read()
	if err != nil {
		return err
	}
	f.Version = 1
	f.Platforms[NormalizeURL(addr)] = c
	return write(f)
}

// Delete forgets the sign-in for a platform. Forgetting one that isn't
// there is not an error.
func Delete(addr string) error {
	f, err := read()
	if err != nil {
		return err
	}
	key := NormalizeURL(addr)
	if _, ok := f.Platforms[key]; !ok {
		return nil
	}
	delete(f.Platforms, key)
	return write(f)
}
