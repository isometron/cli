package auth

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func useConfigDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	return filepath.Join(dir, "isometron")
}

var cred = Credential{Token: "iso_secret", Login: "alice", SavedAt: time.Date(2026, 12, 22, 10, 0, 0, 0, time.UTC)}

func TestSaveLoadRoundTrip(t *testing.T) {
	useConfigDir(t)
	if err := Save("http://localhost:8000", cred); err != nil {
		t.Fatal(err)
	}
	got, ok, err := Load("http://localhost:8000")
	if err != nil || !ok || got != cred {
		t.Errorf("Load = %+v %v %v, want %+v", got, ok, err, cred)
	}
}

func TestLoadWithoutFileIsNotSignedIn(t *testing.T) {
	useConfigDir(t)
	if _, ok, err := Load("http://localhost:8000"); ok || err != nil {
		t.Errorf("Load = %v %v, want false, nil", ok, err)
	}
}

func TestOneEntryPerAddress(t *testing.T) {
	useConfigDir(t)
	if err := Save("http://LOCALHOST:8000/", cred); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := Load("http://localhost:8000"); !ok {
		t.Error("the same platform written differently should be the same entry")
	}
	other := Credential{Token: "iso_prod", Login: "alice"}
	if err := Save("https://api.isometron.dev", other); err != nil {
		t.Fatal(err)
	}
	a, _, _ := Load("http://localhost:8000")
	b, _, _ := Load("https://api.isometron.dev")
	if a.Token != "iso_secret" || b.Token != "iso_prod" {
		t.Errorf("entries mixed up: %q %q", a.Token, b.Token)
	}
}

func TestFilesArePrivate(t *testing.T) {
	dir := useConfigDir(t)
	if err := Save("http://localhost:8000", cred); err != nil {
		t.Fatal(err)
	}
	for path, want := range map[string]os.FileMode{dir: 0o700, filepath.Join(dir, "credentials.json"): 0o600} {
		st, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := st.Mode().Perm(); got != want {
			t.Errorf("%s mode = %o, want %o", path, got, want)
		}
	}
}

func TestRefuseWorldReadable(t *testing.T) {
	useConfigDir(t)
	if err := Save("http://localhost:8000", cred); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(Path(), 0o644); err != nil {
		t.Fatal(err)
	}
	_, _, err := Load("http://localhost:8000")
	if err == nil || !strings.Contains(err.Error(), "chmod 600 "+Path()) {
		t.Errorf("err = %v, want it to say chmod 600 <path>", err)
	}
}

func TestCorruptFileIsExplained(t *testing.T) {
	dir := useConfigDir(t)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(Path(), []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := Load("http://localhost:8000"); err == nil || !strings.Contains(err.Error(), "isn't valid JSON") {
		t.Errorf("Load err = %v", err)
	}
	if err := Save("http://localhost:8000", cred); err == nil {
		t.Error("Save overwrote a damaged credentials file")
	}
	if b, _ := os.ReadFile(Path()); string(b) != "{not json" {
		t.Errorf("file changed: %q", b)
	}
}

func TestDeleteLastEntry(t *testing.T) {
	useConfigDir(t)
	if err := Save("http://localhost:8000", cred); err != nil {
		t.Fatal(err)
	}
	if err := Delete("http://localhost:8000/"); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := Load("http://localhost:8000"); ok || err != nil {
		t.Errorf("after Delete: %v %v", ok, err)
	}
	if err := Delete("http://localhost:8000"); err != nil {
		t.Errorf("deleting a missing entry: %v", err)
	}
}

func TestXDGConfigHome(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	if got, want := Path(), filepath.Join(dir, "isometron", "credentials.json"); got != want {
		t.Errorf("Path = %q, want %q", got, want)
	}
	t.Setenv("XDG_CONFIG_HOME", "")
	home, _ := os.UserHomeDir()
	if got, want := Path(), filepath.Join(home, ".config", "isometron", "credentials.json"); got != want {
		t.Errorf("Path = %q, want %q", got, want)
	}
}

func TestNormalizeURL(t *testing.T) {
	for in, want := range map[string]string{
		"http://LOCALHOST:8000/":        "http://localhost:8000",
		"HTTPS://Api.Isometron.dev//":   "https://api.isometron.dev",
		"https://api.isometron.dev/v1/": "https://api.isometron.dev/v1",
	} {
		if got := NormalizeURL(in); got != want {
			t.Errorf("NormalizeURL(%q) = %q, want %q", in, got, want)
		}
	}
}
