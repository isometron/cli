package cli

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"net"
	"net/url"
	"os"
	"strings"
	"syscall"
	"testing"
)

// Only a failure to connect reads as "can't reach"; a connection that breaks
// after it was made says it was lost.
func TestTransportErrorKinds(t *testing.T) {
	const base = "https://iso.example"
	wrap := func(err error) error { return &url.Error{Op: "Post", URL: base + "/submissions", Err: err} }
	reset := &os.SyscallError{Syscall: "read", Err: syscall.ECONNRESET}
	for name, c := range map[string]struct {
		err  error
		want string
	}{
		"dial":         {wrap(&net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}), "Can't reach the platform at " + base},
		"proxyconnect": {wrap(&net.OpError{Op: "proxyconnect", Net: "tcp", Err: syscall.ECONNREFUSED}), "Can't reach the platform at " + base},
		"dns":          {wrap(&net.OpError{Op: "dial", Net: "tcp", Err: &net.DNSError{Err: "no such host", Name: "iso.example"}}), "Can't reach the platform at " + base},
		"bare dns":     {wrap(&net.DNSError{Err: "no such host", Name: "iso.example"}), "Can't reach the platform at " + base},
		"read reset":   {wrap(&net.OpError{Op: "read", Net: "tcp", Err: reset}), "The connection to " + base + " was lost while sending: "},
		"write reset":  {wrap(&net.OpError{Op: "write", Net: "tcp", Err: &os.SyscallError{Syscall: "write", Err: syscall.EPIPE}}), "The connection to " + base + " was lost while sending: "},
		"eof":          {wrap(io.EOF), "The connection to " + base + " was lost while sending: EOF"},
		"other":        {wrap(errors.New("something odd")), "Couldn't send to " + base + ": something odd"},
	} {
		if got := transportError(c.err, base); !strings.HasPrefix(got, c.want) {
			t.Errorf("%s: %q, want it to start %q", name, got, c.want)
		}
	}
}

// A platform that drops the connection mid-upload: "lost", not "can't reach",
// and the token is never shown.
func TestSubmitConnectionLost(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			// Read the request line, then reset the connection.
			bufio.NewReader(c).ReadString('\n')
			c.(*net.TCPConn).SetLinger(0)
			c.Close()
		}
	}()
	t.Setenv("ISOMETRON_TOKEN", "iso_secret_value")
	base := "http://" + ln.Addr().String()
	var out, errb bytes.Buffer
	code := Main([]string{"submit", "--url", base, resultFile(t, t.TempDir(), "a.json")}, &out, &errb)
	all := out.String() + errb.String()
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(all, "The connection to "+base+" was lost while sending") || strings.Contains(all, "Can't reach") {
		t.Errorf("output = %q", all)
	}
	if strings.Contains(all, "iso_secret_value") {
		t.Error("the token was printed")
	}
}
