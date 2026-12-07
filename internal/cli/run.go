package cli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/isometron/cli/internal/fit"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/modelfiles"
	"github.com/isometron/cli/internal/prompt"
	"github.com/isometron/cli/internal/spec"
)

// stdin and isInteractive are variables so tests can replace them.
var (
	stdin         io.Reader = os.Stdin
	isInteractive           = prompt.StdinIsTerminal
)

type runOptions struct {
	models        string
	modelsDir     string
	out           string
	llamaBench    string
	noUpdateCheck bool
	yes           bool
}

func runRun(args []string, stdout, stderr io.Writer) int {
	var o runOptions
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&o.models, "models", "", "comma-separated model IDs (default: every standard model that fits)")
	fs.StringVar(&o.modelsDir, "models-dir", os.Getenv("ISOMETRON_MODELS_DIR"), "folder with model files you already have (env ISOMETRON_MODELS_DIR)")
	fs.StringVar(&o.out, "out", "isometron-results", "folder for result files")
	fs.StringVar(&o.llamaBench, "llama-bench", "", "path to llama-bench (default: llama-bench on PATH)")
	fs.BoolVar(&o.noUpdateCheck, "no-update-check", os.Getenv("ISOMETRON_NO_UPDATE_CHECK") == "1", "skip checking for a newer CLI")
	fs.BoolVar(&o.yes, "yes", false, "answer every question with its default (for scripts)")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	machine, err := hw.Detect()
	if err != nil {
		fmt.Fprintf(stderr, "Could not detect this machine: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "Machine: %s, %s %s\n\n", machine.Summary(), machine.OS, machine.OSVersion)

	models, err := selectModels(o, machine, stdout)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if len(models) == 0 {
		fmt.Fprintln(stdout, "No models to run.")
		return 1
	}

	ctx := context.Background()
	failed := false
	for _, m := range models {
		path, err := prepare(ctx, m, o.modelsDir, stdout)
		if err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", m.ID, err)
			failed = true
			continue
		}
		fmt.Fprintf(stdout, "%s: ready (%s)\n", m.ID, path)
		fmt.Fprintf(stdout, "%s: benchmarking not implemented yet\n", m.ID)
	}
	if failed {
		return 1
	}
	return 0
}

// selectModels resolves --models (or every model that fits), asking before
// running a requested model that likely won't fit.
func selectModels(o runOptions, machine hw.Machine, stdout io.Writer) ([]spec.Model, error) {
	usable := fit.UsableMemory(machine)
	if o.models == "" {
		var fitting []spec.Model
		for _, m := range spec.Models() {
			if fit.Fits(m, usable) {
				fitting = append(fitting, m)
			}
		}
		return fitting, nil
	}

	var chosen []spec.Model
	for _, id := range strings.Split(o.models, ",") {
		id = strings.TrimSpace(id)
		m, ok := spec.ByID(id)
		if !ok {
			var ids []string
			for _, sm := range spec.Models() {
				ids = append(ids, sm.ID)
			}
			return nil, fmt.Errorf("unknown model %q; valid IDs: %s", id, strings.Join(ids, ", "))
		}
		if !fit.Fits(m, usable) {
			q := fmt.Sprintf("%s likely won't fit (needs ~%.1f GB, you have %.1f GB usable). Continue?",
				m.ID, float64(fit.Required(m))/1e9, float64(usable)/1e9)
			if !prompt.Confirm(stdin, stdout, q, isInteractive(), o.yes, false) {
				if !isInteractive() || o.yes {
					fmt.Fprintln(stdout, q+" no")
				}
				fmt.Fprintf(stdout, "Skipping %s.\n", m.ID)
				continue
			}
		}
		chosen = append(chosen, m)
	}
	return chosen, nil
}

// prepare finds a verified copy of the model's file or downloads it.
func prepare(ctx context.Context, m spec.Model, modelsDir string, stdout io.Writer) (string, error) {
	path, ok, err := modelfiles.Locate(m, modelsDir)
	var hm *modelfiles.HashMismatchError
	if errors.As(err, &hm) {
		return "", fmt.Errorf("%v\nThis file won't be used. Remove or replace it, or run without --models-dir to download the pinned file", err)
	}
	if err != nil {
		return "", err
	}
	if ok {
		return path, nil
	}
	return modelfiles.Download(ctx, m, stdout)
}
