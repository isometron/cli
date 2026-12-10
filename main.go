// Command isometron runs the Isometron benchmark for local LLMs.
package main

import (
	"os"

	"github.com/isometron/cli/internal/cli"
)

func main() {
	os.Exit(cli.Main(os.Args[1:], os.Stdout, os.Stderr))
}
