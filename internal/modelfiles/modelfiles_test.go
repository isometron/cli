package modelfiles

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/isometron/cli/internal/spec"
)

var testModTime = time.Unix(1700000000, 0)

// testFile is 1 MiB of deterministic content served by a fake Hugging Face.
var testFile = bytes.Repeat([]byte("isometron-test-model-data-"), 40330)[:1<<20]

func testModel() spec.Model {
	sum := sha256.Sum256(testFile)
	return spec.Model{ID: "test-model", GGUF: spec.GGUF{
		Repository: "org/repo", Revision: "abc123", File: "test.gguf",
		SizeBytes: int64(len(testFile)), SHA256: hex.EncodeToString(sum[:]),
	}}
}

// fakeHF serves testFile at /org/repo/resolve/abc123/test.gguf, honoring Range.
func fakeHF(t *testing.T, body []byte, ranges *[]string) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/org/repo/resolve/abc123/test.gguf" {
			http.NotFound(w, r)
			return
		}
		if ranges != nil {
			*ranges = append(*ranges, r.Header.Get("Range"))
		}
		http.ServeContent(w, r, "test.gguf", testModTime, bytes.NewReader(body))
	}))
	t.Cleanup(srv.Close)
	old := baseURL
	baseURL = srv.URL
	t.Cleanup(func() { baseURL = old })
}

func useTempCache(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", dir)
	return filepath.Join(dir, "isometron")
}

func TestCacheDirUsesXDG(t *testing.T) {
	want := useTempCache(t)
	if got := CacheDir(); got != want {
		t.Errorf("CacheDir() = %q, want %q", got, want)
	}
}

func TestDownloadVerifies(t *testing.T) {
	cache := useTempCache(t)
	fakeHF(t, testFile, nil)
	path, err := Download(context.Background(), testModel(), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(cache, "models", "test.gguf"); path != want {
		t.Errorf("path = %q, want %q", path, want)
	}
	if got, _ := os.ReadFile(path); !bytes.Equal(got, testFile) {
		t.Error("downloaded content differs")
	}
	if _, err := os.Stat(path + ".part"); !os.IsNotExist(err) {
		t.Error(".part file left behind")
	}
}

func TestDownloadResumesPartialFile(t *testing.T) {
	cache := useTempCache(t)
	var ranges []string
	fakeHF(t, testFile, &ranges)
	part := filepath.Join(cache, "models", "test.gguf.part")
	if err := os.MkdirAll(filepath.Dir(part), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(part, testFile[:300*1024], 0o644); err != nil {
		t.Fatal(err)
	}
	path, err := Download(context.Background(), testModel(), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if len(ranges) != 1 || ranges[0] != "bytes=307200-" {
		t.Errorf("Range headers = %q, want [bytes=307200-]", ranges)
	}
	if got, _ := os.ReadFile(path); !bytes.Equal(got, testFile) {
		t.Error("resumed content differs")
	}
}

func TestDownloadHashMismatchLeavesNoFile(t *testing.T) {
	cache := useTempCache(t)
	corrupt := append([]byte{}, testFile...)
	corrupt[500] ^= 0xff
	fakeHF(t, corrupt, nil)
	_, err := Download(context.Background(), testModel(), io.Discard)
	var hm *HashMismatchError
	if !errors.As(err, &hm) {
		t.Fatalf("err = %v, want *HashMismatchError", err)
	}
	for _, p := range []string{"test.gguf", "test.gguf.part"} {
		if _, err := os.Stat(filepath.Join(cache, "models", p)); !os.IsNotExist(err) {
			t.Errorf("%s exists after a hash mismatch", p)
		}
	}
}

func TestModelsDirHashMismatchIsRefused(t *testing.T) {
	useTempCache(t)
	dir := t.TempDir()
	userFile := filepath.Join(dir, "test.gguf")
	if err := os.WriteFile(userFile, []byte("not the right model"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, ok, err := Locate(testModel(), dir, io.Discard)
	var hm *HashMismatchError
	if ok || !errors.As(err, &hm) {
		t.Fatalf("Locate = ok %v, err %v; want *HashMismatchError", ok, err)
	}
	if hm.Path != userFile {
		t.Errorf("mismatch path = %q, want %q", hm.Path, userFile)
	}
	if _, err := os.Stat(userFile); err != nil {
		t.Error("the user's file was removed; it must never be touched")
	}
}

func TestLocateFindsVerifiedFileInModelsDir(t *testing.T) {
	useTempCache(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "test.gguf"), testFile, 0o644); err != nil {
		t.Fatal(err)
	}
	path, ok, err := Locate(testModel(), dir, io.Discard)
	if err != nil || !ok || path != filepath.Join(dir, "test.gguf") {
		t.Errorf("Locate = %q %v %v", path, ok, err)
	}
}

func TestLocateMissingIsNotAnError(t *testing.T) {
	useTempCache(t)
	if _, ok, err := Locate(testModel(), t.TempDir(), io.Discard); ok || err != nil {
		t.Errorf("Locate = ok %v, err %v; want false, nil", ok, err)
	}
}

func TestCorruptCachedFileIsReplaced(t *testing.T) {
	cache := useTempCache(t)
	cached := filepath.Join(cache, "models", "test.gguf")
	if err := os.MkdirAll(filepath.Dir(cached), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cached, []byte("corrupted"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := Locate(testModel(), "", io.Discard); ok || err != nil {
		t.Fatalf("Locate = ok %v, err %v; want false, nil (re-download)", ok, err)
	}
	if _, err := os.Stat(cached); !os.IsNotExist(err) {
		t.Error("corrupt cached file should have been removed")
	}
}

func TestVerifiedCacheSkipsRehash(t *testing.T) {
	useTempCache(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "test.gguf"), testFile, 0o644); err != nil {
		t.Fatal(err)
	}
	var calls atomic.Int32
	old := hashFile
	hashFile = func(p string) (string, error) { calls.Add(1); return old(p) }
	t.Cleanup(func() { hashFile = old })

	for i := 0; i < 3; i++ {
		if _, ok, err := Locate(testModel(), dir, io.Discard); !ok || err != nil {
			t.Fatalf("Locate #%d = %v %v", i, ok, err)
		}
	}
	if n := calls.Load(); n != 1 {
		t.Errorf("file hashed %d times, want 1", n)
	}
}

func TestInsufficientDiskSpace(t *testing.T) {
	err := CheckDiskSpace(t.TempDir(), 1<<62)
	if err == nil {
		t.Fatal("want an error when the disk is too small")
	}
	if !strings.Contains(err.Error(), "GB needed") || !strings.Contains(err.Error(), "GB free") {
		t.Errorf("error %q should state needed and free space in GB", err)
	}
}

func TestIsCachedOnlyForVerifiedFiles(t *testing.T) {
	useTempCache(t)
	fakeHF(t, testFile, nil)
	if IsCached(testModel(), "") {
		t.Error("nothing downloaded yet; IsCached should be false")
	}
	if _, err := Download(context.Background(), testModel(), io.Discard); err != nil {
		t.Fatal(err)
	}
	if !IsCached(testModel(), "") {
		t.Error("verified download should be cached")
	}
}

func TestDownloadSizeCountsOnlyMissingModels(t *testing.T) {
	useTempCache(t)
	fakeHF(t, testFile, nil)
	m := testModel()
	if got := DownloadSize([]spec.Model{m}, ""); got != m.GGUF.SizeBytes {
		t.Errorf("before download: DownloadSize = %d, want %d", got, m.GGUF.SizeBytes)
	}
	if _, err := Download(context.Background(), m, io.Discard); err != nil {
		t.Fatal(err)
	}
	if got := DownloadSize([]spec.Model{m}, ""); got != 0 {
		t.Errorf("after download: DownloadSize = %d, want 0", got)
	}
}

func TestFreeBytesOfMissingDirUsesParent(t *testing.T) {
	free, ok := FreeBytes(filepath.Join(t.TempDir(), "not", "created", "yet"))
	if !ok || free <= 0 {
		t.Errorf("FreeBytes = %d, %v; want a positive size from the nearest existing parent", free, ok)
	}
}

// Redrawing the progress line must clear what was there before, or leftovers
// (such as arrow keys the terminal echoed) stay visible beside it.
func TestProgressLineClearsRestOfLine(t *testing.T) {
	var buf bytes.Buffer
	(&progressWriter{out: &buf, name: "m", done: 1e9, total: 2e9}).print()
	if !strings.HasPrefix(buf.String(), "\r\x1b[K") {
		t.Errorf("progress line %q should start with \\r\\x1b[K", buf.String())
	}
}

func TestCheckModelsDir(t *testing.T) {
	if err := CheckModelsDir(""); err != nil {
		t.Errorf("empty: %v", err)
	}
	if err := CheckModelsDir(t.TempDir()); err != nil {
		t.Errorf("folder: %v", err)
	}
	missing := filepath.Join(t.TempDir(), "nope")
	if err := CheckModelsDir(missing); err == nil || err.Error() != "--models-dir "+missing+" is not a folder" {
		t.Errorf("missing: %v", err)
	}
	file := filepath.Join(t.TempDir(), "a-file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckModelsDir(file); err == nil {
		t.Error("a file was accepted as --models-dir")
	}
}

// Hashing a big file takes a while, so say so; a remembered file is silent.
func TestLocateSaysWhenItHashes(t *testing.T) {
	useTempCache(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "test.gguf"), testFile, 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if _, ok, err := Locate(testModel(), dir, &out); !ok || err != nil {
		t.Fatalf("Locate = %v %v", ok, err)
	}
	if got, want := out.String(), "Verifying test.gguf (SHA-256)...\n"; got != want {
		t.Errorf("first Locate printed %q, want %q", got, want)
	}
	out.Reset()
	if _, ok, err := Locate(testModel(), dir, &out); !ok || err != nil {
		t.Fatalf("second Locate = %v %v", ok, err)
	}
	if out.Len() != 0 {
		t.Errorf("a remembered file printed %q", out.String())
	}
}

// A full-size file in --models-dir that hasn't been hashed yet is never
// downloaded (a mismatch is refused, not replaced), so it needs no disk space.
func TestDownloadSizeTrustsFullSizeModelsDirFile(t *testing.T) {
	useTempCache(t)
	m := testModel()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "test.gguf"), testFile, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := DownloadSize([]spec.Model{m}, dir); got != 0 {
		t.Errorf("full-size models-dir file: DownloadSize = %d, want 0", got)
	}
	if err := os.WriteFile(filepath.Join(dir, "test.gguf"), testFile[:100], 0o644); err != nil {
		t.Fatal(err)
	}
	if got := DownloadSize([]spec.Model{m}, dir); got != m.GGUF.SizeBytes {
		t.Errorf("short models-dir file: DownloadSize = %d, want %d", got, m.GGUF.SizeBytes)
	}
}
