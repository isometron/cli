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
	for _, line := range []string{
		"/usr/bin/python3.12 -m vllm serve x",
		"/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3-4B",       // vllm's console script, as ps shows it
		"/opt/venv/bin/python -u /opt/venv/bin/vllm serve x --port 8000", // with an interpreter flag
	} {
		if got := OtherServers(line); !slices.Equal(got, []string{"vLLM"}) {
			t.Errorf("%q: got %q, want vLLM", line, got)
		}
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
		"python3 train.py -m vllm",
		"/usr/bin/python3 /usr/local/bin/vllm --version",
		"vllm --help",
		"",
	}, "\n")
	if got := OtherServers(ps); len(got) != 0 {
		t.Errorf("false positives: %q", got)
	}
}

func TestBundlePathInArgumentIsNotAServer(t *testing.T) {
	for _, line := range []string{"/bin/cat notes/Ollama.app/readme", "/usr/bin/zip -r backup Ollama.app/Contents"} {
		if got := OtherServers(line); len(got) != 0 {
			t.Errorf("%q: got %q", line, got)
		}
	}
	if got := OtherServers("/Applications/LM Studio.app/Contents/MacOS/LM Studio"); !slices.Equal(got, []string{"LM Studio"}) {
		t.Errorf("the real bundle: %q", got)
	}
}

func TestLlmsterIsLMStudio(t *testing.T) {
	if got := OtherServers("/home/u/.lmstudio/llmster/llmster --port 1234"); !slices.Equal(got, []string{"LM Studio"}) {
		t.Errorf("got %q", got)
	}
}

// An app installed in a folder whose name has a space is still found, while
// a program that only names a bundle in its arguments still isn't.
func TestBundleInFolderWithSpace(t *testing.T) {
	for line, want := range map[string]string{
		"/Users/x/My Apps/Ollama.app/Contents/Resources/ollama serve":           "Ollama",
		"/Users/x/My Apps/Ollama.app/Contents/MacOS/Ollama":                     "Ollama",
		"/Volumes/Work Disk/Apps/LM Studio.app/Contents/MacOS/LM Studio --type": "LM Studio",
	} {
		if got := OtherServers(line); !slices.Equal(got, []string{want}) {
			t.Errorf("%q: got %q, want %s", line, got, want)
		}
	}
	for _, line := range []string{
		"/bin/cat notes/Ollama.app/readme",
		"/bin/cat My Apps/Ollama.app/readme",
		"/usr/bin/less /Users/x/My Apps/Ollama.app/Contents/Info.plist",
		"/usr/bin/zip -r My Apps/Ollama.app/Contents/x",
	} {
		if got := OtherServers(line); len(got) != 0 {
			t.Errorf("%q: got %q", line, got)
		}
	}
}
