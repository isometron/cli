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
func StdinIsTerminal() bool {
	st, err := os.Stdin.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}
