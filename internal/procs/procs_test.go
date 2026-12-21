package procs

import (
	"slices"
	"strings"
	"testing"
)

func TestOtherServers(t *testing.T) {
	ps := strings.Join([]string{
		"/sbin/launchd",
		"/usr/local/bin/llama-server -m /models/q.gguf --port 8080",
		"/Applications/Ollama.app/Contents/Resources/ollama serve",
		"/Applications/Ollama.app/Contents/MacOS/Ollama",
		"/usr/local/bin/ollama runner --model /x",
		"/Applications/LM Studio.app/Contents/MacOS/LM Studio",
		"/Applications/LM Studio.app/Contents/Frameworks/LM Studio Helper.app/Contents/MacOS/LM Studio Helper --type=gpu",
		"python3 -m vllm.entrypoints.openai.api_server --model x",
		"vllm serve meta/llama",
	}, "\n")
	want := []string{"LM Studio", "Ollama", "llama-server", "vLLM"}
	if got := OtherServers(ps); !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := OtherServers("/usr/bin/python3.12 -m vllm serve x"); !slices.Equal(got, []string{"vLLM"}) {
		t.Errorf("python -m vllm: %q", got)
	}
}

// Programs that merely mention a server in their arguments aren't servers.
func TestOtherServersIgnoresMentionsInArguments(t *testing.T) {
	ps := strings.Join([]string{
		"vim /home/u/notes/ollama.md",
		"tail -f llama-server.log",
		"grep vllm serve.txt",
		"/usr/bin/llama-bench -m x",
		"open /Applications/Ollama.app/Contents/MacOS/Ollama",
		"/usr/bin/less /Applications/LM Studio.app/README",
		"python3 -m pip install vllm",
		"vllm --help",
		"",
	}, "\n")
	if got := OtherServers(ps); len(got) != 0 {
		t.Errorf("false positives: %q", got)
	}
}
