// Package prompt asks yes/no questions without ever blocking a script.
package prompt

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"
)

// Confirm asks question and returns the answer. When not interactive, or when
// assumeYes is set (--yes), it returns defaultYes without reading input.
func Confirm(in io.Reader, out io.Writer, question string, interactive, assumeYes, defaultYes bool) bool {
	if !interactive || assumeYes {
		return defaultYes
	}
	choices := "[y/N]"
	if defaultYes {
		choices = "[Y/n]"
	}
	fmt.Fprintf(out, "%s %s ", question, choices)
	line, _ := bufio.NewReader(in).ReadString('\n')
	switch strings.ToLower(strings.TrimSpace(line)) {
	case "y", "yes":
		return true
	case "n", "no":
		return false
	default:
		return defaultYes
	}
}

// StdinIsTerminal reports whether standard input is an interactive terminal.
func StdinIsTerminal() bool { return isTerminal(os.Stdin) }

// isTerminal reports whether f is a terminal. A character device is required,
// and /dev/null (also a character device, typical for cron jobs and scripts)
// is excluded. The standard library has no isatty, and this avoids a dependency.
func isTerminal(f *os.File) bool {
	st, err := f.Stat()
	if err != nil || st.Mode()&os.ModeCharDevice == 0 {
		return false
	}
	if null, err := os.Stat(os.DevNull); err == nil && os.SameFile(st, null) {
		return false
	}
	return true
}
