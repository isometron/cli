package cli

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/isometron/cli/internal/auth"
	"github.com/isometron/cli/internal/submit"
)

// defaultAPIURL is the local platform; set ISOMETRON_API_URL for a hosted one.
// localhost, not 127.0.0.1: platform v0.3's sign-in pages live on localhost.
const defaultAPIURL = "http://localhost:8000"

// platformURL is the platform address every command uses: the --url flag, else
// ISOMETRON_API_URL, else the local default, without a trailing slash.
func platformURL(flagValue string) string {
	u := flagValue
	if u == "" {
		u = os.Getenv("ISOMETRON_API_URL")
	}
	if u == "" {
		u = defaultAPIURL
	}
	return strings.TrimRight(u, "/")
}

// reasonText says why a file waits for review, in words.
var reasonText = map[string]string{
	"new_hardware":         "new hardware",
	"confirm_all_in_one":   "confirm which product this is",
	"release_date_unknown": "llama.cpp build date unknown",
}

func runSubmit(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("submit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	apiURL := fs.String("url", "", "platform address (env ISOMETRON_API_URL; default "+defaultAPIURL+")")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: isometron submit [--url URL] FILE|FOLDER...")
		fs.PrintDefaults()
	}
	// Flags may come before or after the files.
	var paths []string
	for {
		if err := fs.Parse(args); err != nil {
			return 2
		}
		if fs.NArg() == 0 {
			break
		}
		paths = append(paths, fs.Arg(0))
		args = fs.Args()[1:]
	}
	if len(paths) == 0 {
		fs.Usage()
		return 2
	}
	base := platformURL(*apiURL)
	if err := submit.CheckURL(base); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	cred, signedIn, err := credentialFor(base)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	if !signedIn {
		fmt.Fprintf(stderr, "Not signed in to %s. Run `isometron login`.\n", base)
		return 2
	}
	files := submit.ExpandPaths(paths)
	if !submitFiles(files, base, cred, stdout) {
		return 1
	}
	return 0
}

// credential is what submit signs in with; Source says where it came from
// ("env-token", "login" or "admin-key"), for messages.
type credential struct {
	Token, Key, Login, Source string
}

// credentialFor picks the sign-in for a platform: ISOMETRON_TOKEN, else the
// saved login, else ISOMETRON_ADMIN_KEY (until platform v1.0). ok is false
// when there is none.
func credentialFor(addr string) (credential, bool, error) {
	if t := os.Getenv("ISOMETRON_TOKEN"); t != "" {
		return credential{Token: t, Source: "env-token"}, true, nil
	}
	c, ok, err := auth.Load(addr)
	if err != nil {
		return credential{}, false, err
	}
	if ok {
		return credential{Token: c.Token, Login: c.Login, Source: "login"}, true, nil
	}
	if k := os.Getenv("ISOMETRON_ADMIN_KEY"); k != "" {
		return credential{Key: k, Source: "admin-key"}, true, nil
	}
	return credential{}, false, nil
}

// submitFiles sends files with cred, printing a line per file and a summary.
// It returns false when any file was rejected or couldn't be sent.
func submitFiles(files []string, base string, cred credential, stdout io.Writer) bool {
	client := submit.Client{BaseURL: base, Token: cred.Token, Key: cred.Key}
	counts := map[string]int{}
	sent, notSent := 0, 0
	failed := false
	for i, path := range files {
		name := filepath.Base(path)
		body, err := submit.CheckFile(path)
		if err != nil {
			fmt.Fprintf(stdout, "%s: not sent: %v\n", name, err)
			notSent++
			failed = true
			continue
		}
		out, err := client.Send(context.Background(), name, body)
		if err != nil {
			msg, stop := sendError(err, base, cred.Source)
			fmt.Fprintf(stdout, "%s: not sent: %s\n", name, msg)
			notSent++
			failed = true
			if stop { // every other file would get the same answer
				notSent += len(files) - i - 1
				break
			}
			continue
		}
		sent++
		counts[out.Status]++
		fmt.Fprintln(stdout, outcomeLine(name, out))
		for _, e := range out.Errors {
			fmt.Fprintf(stdout, "    %s\n", e)
		}
		if out.Status == "rejected" {
			failed = true
		}
	}

	fmt.Fprintln(stdout)
	if sent > 0 {
		var parts []string
		for _, s := range []struct{ status, text string }{
			{"published", "published"},
			{"needs_review", "waiting for review"},
			{"duplicate", "already on the platform"},
			{"rejected", "rejected"},
		} {
			if n := counts[s.status]; n > 0 {
				parts = append(parts, fmt.Sprintf("%d %s", n, s.text))
			}
		}
		fmt.Fprintf(stdout, "Sent %s: %s.\n", plural(sent, "file"), strings.Join(parts, ", "))
	}
	if notSent > 0 {
		verb := "weren't"
		if notSent == 1 {
			verb = "wasn't"
		}
		fmt.Fprintf(stdout, "%s %s sent.\n", plural(notSent, "file"), verb)
	}
	return !failed
}

// sendError explains a failed send, and whether the rest should be skipped.
// source is where the credential came from, so a refusal says how to fix it.
func sendError(err error, base, source string) (msg string, stop bool) {
	var he *submit.HTTPError
	if errors.As(err, &he) {
		switch he.Code {
		case http.StatusUnauthorized:
			switch source {
			case "admin-key":
				return "The platform refused the key in ISOMETRON_ADMIN_KEY.", true
			case "env-token":
				return refusal(he.ErrCode) + " Replace ISOMETRON_TOKEN, or unset it and run `isometron login`.", true
			}
			return refusal(he.ErrCode) + " Run `isometron login`.", true
		case http.StatusNotFound:
			return fmt.Sprintf("Submissions are switched off on %s, or it isn't the Isometron API.", base), true
		}
		if he.Code >= 300 && he.Code < 400 { // every file would be redirected too
			return he.Error(), true
		}
		return he.Error(), false
	}
	var ue interface{ Timeout() bool }
	if errors.As(err, &ue) && ue.Timeout() {
		return fmt.Sprintf("The platform at %s didn't answer in time.", base), true
	}
	return transportError(err, base), true
}

// transportError explains a send that got no HTTP answer. Only a failure to
// connect (dial, proxy or DNS) reads as "can't reach"; a connection that breaks
// once made says it was lost; a certificate problem says so, and anything
// else shows Go's own message (which never contains the token or key: they go
// in headers, and Go doesn't echo header values in its errors).
func transportError(err error, base string) string {
	var certErr *tls.CertificateVerificationError
	var unknownAuth x509.UnknownAuthorityError
	var hostErr x509.HostnameError
	var invalid x509.CertificateInvalidError
	switch {
	case errors.As(err, &certErr), errors.As(err, &unknownAuth), errors.As(err, &hostErr), errors.As(err, &invalid):
		return fmt.Sprintf("Couldn't connect securely to %s: %s", base, certReason(err))
	}
	// Go's own message, without the "Post <url>:" that url.Error adds.
	reason := err
	var ue *url.Error
	if errors.As(err, &ue) {
		reason = ue.Err
	}
	var opErr *net.OpError
	var dnsErr *net.DNSError
	switch {
	case errors.As(err, &dnsErr), errors.As(err, &opErr) && (opErr.Op == "dial" || opErr.Op == "proxyconnect"):
		return fmt.Sprintf("Can't reach the platform at %s. Is it running?", base)
	case opErr != nil:
		// Connected, then the connection broke (e.g. reset mid-upload).
		return fmt.Sprintf("The connection to %s was lost while sending: %v", base, opErr.Err)
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return fmt.Sprintf("The connection to %s was lost while sending: %v", base, reason)
	}
	return fmt.Sprintf("Couldn't send to %s: %v", base, reason)
}

// certReason is the certificate part of a TLS error, without Go's prefixes.
func certReason(err error) string {
	msg := err.Error()
	if i := strings.LastIndex(msg, "x509: "); i >= 0 {
		return msg[i+len("x509: "):]
	}
	return msg
}

func outcomeLine(name string, o submit.Outcome) string {
	switch o.Status {
	case "published":
		if o.RunID != nil {
			return fmt.Sprintf("%s: published (run %d)", name, *o.RunID)
		}
		return name + ": published"
	case "needs_review":
		var why []string
		for _, r := range o.Reasons {
			if t, ok := reasonText[r]; ok {
				why = append(why, t)
			} else if f, ok := strings.CutPrefix(r, "flagged:"); ok {
				why = append(why, "flagged "+f)
			} else {
				why = append(why, r)
			}
		}
		if len(why) == 0 {
			return name + ": waiting for review"
		}
		return name + ": waiting for review: " + strings.Join(why, ", ")
	case "duplicate":
		return name + ": already on the platform"
	case "rejected":
		return name + ": rejected"
	}
	return name + ": " + o.Status
}

func plural(n int, word string) string {
	if n == 1 {
		return fmt.Sprintf("1 %s", word)
	}
	return fmt.Sprintf("%d %ss", n, word)
}
