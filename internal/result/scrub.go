package result

import (
	"path/filepath"
	"strings"
)

// Scrub replaces every occurrence of the home directory in s with "~".
// An empty home or "/" leaves s unchanged (replacing "/" would mangle every path).
func Scrub(s, home string) string {
	if home == "" {
		return s
	}
	home = filepath.Clean(home)
	if home == "/" || home == "." {
		return s
	}
	return strings.ReplaceAll(s, home, "~")
}
