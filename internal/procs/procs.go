// Package procs finds other model servers in the process list. A server
// running during a benchmark holds memory and competes for memory bandwidth,
// so it can quietly slow results or make larger depths not fit.
package procs

import (
	"path/filepath"
	"slices"
	"strings"
)

// OtherServers returns the model servers in psArgs (one command line per
// line, as `ps -A -o args=` prints them): sorted, without repeats, named
// "llama-server", "Ollama", "LM Studio" or "vLLM". Only the program itself
// counts, never a file or word in its arguments.
func OtherServers(psArgs string) []string {
	var found []string
	for _, line := range strings.Split(psArgs, "\n") {
		if name := server(strings.TrimSpace(line)); name != "" && !slices.Contains(found, name) {
			found = append(found, name)
		}
	}
	slices.Sort(found)
	return found
}

// appServers are macOS app bundles, matched by the bundle the program runs from.
var appServers = map[string]string{"Ollama": "Ollama", "LM Studio": "LM Studio"}

func server(line string) string {
	// An app bundle's path can contain spaces ("LM Studio.app", "My Apps"), so
	// look for the bundle before splitting into arguments.
	if i := strings.Index(line, ".app/"); i > 0 {
		prefix := line[:i]
		name := filepath.Base(prefix)
		if app, ok := appServers[name]; ok && bundleProgram(prefix[:len(prefix)-len(name)], line[i+len(".app/"):]) {
			return app
		}
	}

	f := strings.Fields(line)
	if len(f) == 0 {
		return ""
	}
	switch prog := filepath.Base(f[0]); {
	case prog == "llama-server":
		return "llama-server"
	case prog == "ollama" || prog == "Ollama":
		return "Ollama"
	case prog == "llmster": // LM Studio's headless server (Linux)
		return "LM Studio"
	case prog == "vllm":
		if len(f) > 1 && f[1] == "serve" {
			return "vLLM"
		}
	case strings.HasPrefix(prog, "python"):
		// python [flags] -m vllm…   or   python [flags] /path/to/vllm serve …
		// (vllm's console script). Stop at the first argument that isn't an
		// interpreter flag: what follows belongs to the script.
		for i := 1; i < len(f); i++ {
			switch {
			case f[i] == "-m":
				if i+1 < len(f) && (f[i+1] == "vllm" || strings.HasPrefix(f[i+1], "vllm.")) {
					return "vLLM"
				}
				return ""
			case strings.HasPrefix(f[i], "-"):
				continue
			case filepath.Base(f[i]) == "vllm" && i+1 < len(f) && f[i+1] == "serve":
				return "vLLM"
			default:
				return ""
			}
		}
	}
	return ""
}

// bundleProgram reports whether a command line runs a program from inside an
// app bundle, given the folder holding the bundle and the text after
// "<name>.app/". The folder must be an absolute path with no argument in it
// (" -…" or " /…"). A space elsewhere in the folder is either part of its
// name ("/Users/x/My Apps/") or separates a program from a relative path
// argument ("/bin/cat notes/"), so then the line must also go on into the
// bundle's Contents folder, where a bundle's programs always live.
func bundleProgram(folder, rest string) bool {
	if !strings.HasPrefix(folder, "/") || strings.Contains(folder, " -") || strings.Contains(folder, " /") {
		return false
	}
	return !strings.Contains(folder, " ") || strings.HasPrefix(rest, "Contents/")
}

// JoinNames lists names as "A", "A and B" or "A, B and C".
func JoinNames(names []string) string {
	switch len(names) {
	case 0:
		return ""
	case 1:
		return names[0]
	}
	return strings.Join(names[:len(names)-1], ", ") + " and " + names[len(names)-1]
}
