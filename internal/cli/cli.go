// Package cli implements the isometron command line.
package cli

import (
	"flag"
	"fmt"
	"io"
	"os"
	"text/tabwriter"

	"github.com/isometron/cli/internal/fit"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/modelfiles"
	"github.com/isometron/cli/internal/spec"
	"github.com/isometron/cli/internal/version"
)

const usage = `usage: isometron <command> [flags]

Commands:
  run       run the spec v0.1 benchmark
  submit    send result files to the Isometron platform
  login     sign in to the platform with GitHub
  logout    sign out (revokes this sign-in on the platform)
  whoami    show who you're signed in as
  models    list the standard models
  version   print the CLI and spec versions
`

// Main runs the CLI with args (without the program name) and returns the exit code.
func Main(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	cmd, rest := args[0], args[1:]
	switch cmd {
	case "version":
		return runVersion(rest, stdout, stderr)
	case "models":
		return runModels(rest, stdout, stderr)
	case "run":
		return runRun(rest, stdout, stderr)
	case "submit":
		return runSubmit(rest, stdout, stderr)
	case "login":
		return runLogin(rest, stdout, stderr)
	case "logout":
		return runLogout(rest, stdout, stderr)
	case "whoami":
		return runWhoami(rest, stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	default:
		fmt.Fprintf(stderr, "unknown command %q\n\n%s", cmd, usage)
		return 2
	}
}

func runVersion(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("version", flag.ContinueOnError)
	fs.SetOutput(stderr)
	if err := fs.Parse(args); err != nil {
		return 2
	}
	fmt.Fprintf(stdout, "isometron %s (spec v%s)\n", version.Version, version.SpecVersion)
	return 0
}

func runModels(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("models", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelsDir := fs.String("models-dir", os.Getenv("ISOMETRON_MODELS_DIR"), "folder with model files you already have (env ISOMETRON_MODELS_DIR)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if err := modelfiles.CheckModelsDir(*modelsDir); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	m, err := hw.Detect()
	if err != nil {
		fmt.Fprintf(stdout, "Machine: unknown (%v)\n\n", err)
	} else {
		fmt.Fprintf(stdout, "Machine: %s, %s %s\n", m.Summary(), m.OS, m.OSVersion)
		fmt.Fprintf(stdout, "Model usable memory: %.1f GB\n\n", float64(fit.UsableMemory(m))/1e9)
	}
	usable := fit.UsableMemory(m)
	fmt.Fprintf(stdout, "Standard models (spec v%s):\n\n", spec.Version)
	tw := tabwriter.NewWriter(stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tNAME\tSIZE\tFITS\tCACHED")
	for _, sm := range spec.Models() {
		fits := "no"
		if err == nil && fit.Fits(sm, usable) {
			fits = "yes"
		}
		fmt.Fprintf(tw, "%s\t%s\t%.1f GB\t%s\t%s\n", sm.ID, sm.Name, float64(sm.GGUF.SizeBytes)/1e9, fits, yesNo(modelfiles.IsCached(sm, *modelsDir)))
	}
	tw.Flush()
	return 0
}

func yesNo(b bool) string {
	if b {
		return "yes"
	}
	return "no"
}
