package modelfiles

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/isometron/cli/internal/spec"
)

// baseURL is Hugging Face; a variable so tests can point it at a fake server.
var baseURL = "https://huggingface.co"

// Download fetches the model's pinned file into the cache, resuming a
// previous partial download, and returns its path once the SHA-256 matches.
// On a mismatch nothing is left behind.
func Download(ctx context.Context, m spec.Model, progress io.Writer) (string, error) {
	dir := modelsCacheDir()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	final := filepath.Join(dir, m.GGUF.File)
	part := final + ".part"

	var have int64
	if st, err := os.Stat(part); err == nil {
		have = st.Size()
	}
	if have > m.GGUF.SizeBytes { // stale or wrong partial file
		os.Remove(part)
		have = 0
	}
	if err := CheckDiskSpace(dir, m.GGUF.SizeBytes-have); err != nil {
		return "", err
	}
	if have < m.GGUF.SizeBytes {
		if err := fetch(ctx, m, part, have, progress); err != nil {
			return "", err
		}
	}

	fmt.Fprintf(progress, "Verifying %s (SHA-256)...\n", m.GGUF.File)
	if err := verify(part, m.GGUF.SHA256); err != nil {
		os.Remove(part)
		forget(part)
		if hm, ok := err.(*HashMismatchError); ok {
			hm.Path = final
		}
		return "", err
	}
	forget(part)
	if err := os.Rename(part, final); err != nil {
		return "", err
	}
	remember(final, m.GGUF.SHA256)
	return final, nil
}

func fetch(ctx context.Context, m spec.Model, part string, have int64, progress io.Writer) error {
	url := fmt.Sprintf("%s/%s/resolve/%s/%s", baseURL, m.GGUF.Repository, m.GGUF.Revision, m.GGUF.File)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("downloading %s: %w", m.GGUF.File, err)
	}
	defer resp.Body.Close()

	flags := os.O_CREATE | os.O_WRONLY
	switch {
	case have > 0 && resp.StatusCode == http.StatusPartialContent:
		flags |= os.O_APPEND
	case resp.StatusCode == http.StatusOK:
		flags |= os.O_TRUNC // server ignored the range: start over
		have = 0
	default:
		return fmt.Errorf("downloading %s: %s", m.GGUF.File, resp.Status)
	}
	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()

	pw := &progressWriter{out: progress, name: m.ID, done: have, total: m.GGUF.SizeBytes}
	if _, err := io.Copy(f, io.TeeReader(resp.Body, pw)); err != nil {
		fmt.Fprintln(progress)
		return fmt.Errorf("downloading %s (run again to resume): %w", m.GGUF.File, err)
	}
	pw.print()
	fmt.Fprintln(progress)
	return f.Close()
}

type progressWriter struct {
	out         io.Writer
	name        string
	done, total int64
	last        time.Time
}

func (p *progressWriter) Write(b []byte) (int, error) {
	p.done += int64(len(b))
	if time.Since(p.last) >= 500*time.Millisecond {
		p.print()
	}
	return len(b), nil
}

func (p *progressWriter) print() {
	p.last = time.Now()
	fmt.Fprintf(p.out, "\r\x1b[KDownloading %s: %.2f / %.2f GB (%d%%)",
		p.name, float64(p.done)/1e9, float64(p.total)/1e9, p.done*100/max(p.total, 1))
}
