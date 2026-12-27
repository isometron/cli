package cli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"github.com/isometron/cli/internal/auth"
	"github.com/isometron/cli/internal/submit"
)

// newDevice runs GitHub's device flow; a variable so tests can use a fake GitHub.
var newDevice = func() auth.Device { return auth.Device{} }

// cancelLogin stops a login in progress, as Ctrl-C does; set while login runs
// (tests call it to simulate Ctrl-C).
var cancelLogin = func() {}

// tokenName names the sign-in on the platform's Tokens page: the OS and
// architecture, never the hostname (spec v0.1 §7 treats it as private).
func tokenName() string {
	return fmt.Sprintf("isometron CLI on %s/%s", runtime.GOOS, runtime.GOARCH)
}

// refusal says why the platform refused a credential, from its code.
func refusal(code string) string {
	switch code {
	case "token_expired":
		return "Your sign-in expired after 90 days unused."
	case "token_revoked":
		return "Your sign-in was revoked."
	case "token_invalid":
		return "The platform doesn't recognise your sign-in."
	default:
		return "Not signed in."
	}
}

// reachError explains a request that got no usable answer: only a network
// failure reads as "can't reach"; anything else is said as it is.
func reachError(err error, base string) string {
	var he *submit.HTTPError
	var ne net.Error
	switch {
	case errors.As(err, &he):
		return he.Error()
	case errors.Is(err, context.Canceled):
		return "Stopped."
	case errors.As(err, &ne):
		return fmt.Sprintf("Can't reach the platform at %s. Is it running?", base)
	}
	return err.Error()
}

// deadToken reports whether the platform refused a token as invalid, revoked
// or expired: only then is it safe to forget it.
func deadToken(err error) bool {
	var he *submit.HTTPError
	if !errors.As(err, &he) || he.Code != http.StatusUnauthorized {
		return false
	}
	switch he.ErrCode {
	case "token_invalid", "token_revoked", "token_expired":
		return true
	}
	return false
}

// authFlags parses a command's flags and checks the platform address. ok is
// false (with the exit code) when the command must stop.
func authFlags(fs *flag.FlagSet, args []string, stderr io.Writer) (base string, code int, ok bool) {
	url := fs.String("url", "", "platform address (env ISOMETRON_API_URL; default "+defaultAPIURL+")")
	if err := fs.Parse(args); err != nil {
		return "", 2, false
	}
	if fs.NArg() > 0 {
		fs.Usage()
		return "", 2, false
	}
	base = platformURL(*url)
	if err := submit.CheckURL(base); err != nil {
		fmt.Fprintln(stderr, err)
		return "", 2, false
	}
	return base, 0, true
}

// oldPlatform explains a 404 from the sign-in endpoints.
func oldPlatform(base string) string {
	return fmt.Sprintf("The platform at %s doesn't support signing in from the CLI (it may be older than v0.3.1, or have sign-in switched off).", base)
}

func runLogin(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("login", flag.ContinueOnError)
	fs.SetOutput(stderr)
	name := fs.String("name", "", "name for this sign-in on your Tokens page (default: "+tokenName()+")")
	base, code, ok := authFlags(fs, args, stderr)
	if !ok {
		return code
	}
	if *name == "" {
		*name = tokenName()
	}
	// Check the credentials file before anything is issued, so a problem with
	// it can't leave a fresh sign-in on the platform that was never saved.
	if _, _, err := auth.Load(base); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cancelLogin = cancel
	defer func() { cancelLogin = func() {} }()

	platform := submit.Client{BaseURL: base}
	clientID, err := platform.CLIConfig(ctx)
	var he *submit.HTTPError
	if errors.As(err, &he) && he.Code == http.StatusNotFound {
		fmt.Fprintln(stderr, oldPlatform(base))
		return 1
	}
	if err != nil {
		fmt.Fprintln(stderr, reachError(err, base))
		return 1
	}

	gh := newDevice()
	gh.Unanswered = func() { fmt.Fprintln(stderr, "GitHub isn't answering; still waiting…") }
	dc, err := gh.Start(ctx, clientID)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	fmt.Fprintf(stdout, "To sign in, open %s and enter %s\n", dc.VerificationURI, dc.UserCode)
	fmt.Fprintln(stdout, "Waiting for you to approve in the browser... (Ctrl-C to stop)")
	githubToken, err := gh.Poll(ctx, clientID, dc)
	switch {
	case errors.Is(err, context.Canceled) || ctx.Err() != nil:
		fmt.Fprintln(stderr, "Stopped. Not signed in.")
		return 1
	case errors.Is(err, auth.ErrDenied):
		fmt.Fprintln(stderr, "Sign-in was declined on GitHub. Not signed in.")
		return 1
	case errors.Is(err, auth.ErrExpired):
		fmt.Fprintln(stderr, "The code expired before it was approved. Run `isometron login` again.")
		return 1
	case err != nil:
		fmt.Fprintln(stderr, err)
		return 1
	}

	// From here the platform issues a token. Finish even if Ctrl-C comes now, so
	// a token is never left on the platform that this machine didn't save.
	fmt.Fprintln(stdout, "Finishing sign-in…")
	finish, done := context.WithTimeout(context.Background(), 30*time.Second)
	defer done()
	// Ctrl-C now gets an answer (once) but doesn't stop the exchange.
	exchanged, answered := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(answered)
		select {
		case <-ctx.Done():
			fmt.Fprintln(stderr, "Still finishing sign-in (up to 30 s) so the token isn't left behind…")
		case <-exchanged:
		}
	}()
	token, login, err := platform.ExchangeGitHub(finish, githubToken, *name)
	close(exchanged)
	<-answered
	if errors.As(err, &he) && he.ErrCode == "github_token_invalid" {
		fmt.Fprintln(stderr, "The platform didn't accept the GitHub sign-in (it may be set up with a different GitHub app). Not signed in.")
		return 1
	}
	if errors.As(err, &he) && he.ErrCode == "github_unavailable" {
		fmt.Fprintln(stderr, "The platform couldn't reach GitHub. Try again in a minute.")
		return 1
	}
	if err != nil {
		fmt.Fprintln(stderr, reachError(err, base))
		return 1
	}
	if err := auth.Save(base, auth.Credential{Token: token, Login: login, SavedAt: time.Now().UTC()}); err != nil {
		fmt.Fprintf(stderr, "Signed in, but couldn't save the sign-in: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "Signed in to %s as %s.\n", base, login)
	return 0
}

func runLogout(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("logout", flag.ContinueOnError)
	fs.SetOutput(stderr)
	forget := fs.Bool("forget", false, "forget the sign-in here without asking the platform to revoke it")
	base, code, ok := authFlags(fs, args, stderr)
	if !ok {
		return code
	}
	c, signedIn, err := auth.Load(base)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	if !signedIn {
		fmt.Fprintf(stdout, "Not signed in to %s.\n", base)
		return 0
	}
	if *forget {
		if err := auth.Delete(base); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
		fmt.Fprintf(stdout, "Forgot the sign-in to %s. It still works on the platform until you revoke it on your Tokens page.\n", base)
		return 0
	}
	err = submit.Client{BaseURL: base, Token: c.Token}.RevokeToken(context.Background())
	var he *submit.HTTPError
	if errors.As(err, &he) && he.Code == http.StatusNotFound {
		fmt.Fprintln(stderr, oldPlatform(base))
		fmt.Fprintln(stderr, "The sign-in is still saved here. Revoke it on your Tokens page, then run `isometron logout --forget`.")
		return 1
	}
	if err != nil && !deadToken(err) {
		fmt.Fprintf(stderr, "Couldn't revoke the sign-in: %s\n", reachError(err, base))
		fmt.Fprintln(stderr, "It's still saved here and may still work. Try again, or revoke it on your Tokens page and then run `isometron logout --forget`.")
		return 1
	}
	if err := auth.Delete(base); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	if err != nil {
		fmt.Fprintf(stdout, "Signed out of %s (the platform had already ended that sign-in).\n", base)
	} else {
		fmt.Fprintf(stdout, "Signed out of %s.\n", base)
	}
	return 0
}

func runWhoami(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("whoami", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base, code, ok := authFlags(fs, args, stderr)
	if !ok {
		return code
	}
	c, signedIn, err := auth.Load(base)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	if !signedIn {
		fmt.Fprintf(stderr, "Not signed in to %s. Run `isometron login`.\n", base)
		return 2
	}
	me, err := submit.Client{BaseURL: base, Token: c.Token}.Me(context.Background())
	var he *submit.HTTPError
	if errors.As(err, &he) && he.Code == http.StatusUnauthorized {
		fmt.Fprintf(stderr, "%s Run `isometron login`.\n", refusal(he.ErrCode))
		return 1
	}
	if errors.As(err, &he) && he.Code == http.StatusNotFound {
		fmt.Fprintln(stderr, oldPlatform(base))
		return 1
	}
	if err != nil {
		fmt.Fprintln(stderr, reachError(err, base))
		return 1
	}
	role := me.Tier + " tier"
	if me.IsAdmin {
		role = "admin"
	}
	fmt.Fprintf(stdout, "Signed in to %s as %s (%s).\n", base, me.Login, role)
	return 0
}
