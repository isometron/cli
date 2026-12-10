// Package spec holds the fixed values of Isometron benchmark spec v0.1 and
// its standard model list, embedded from the methodology repo's models.json.
package spec

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"strconv"
)

// Version is the spec version these values belong to.
const Version = "0.1"

// Test matrix and repetitions (spec sections 3 and 4).
const (
	PromptTokens = 512
	GenTokens    = 128
	Repetitions  = 5
)

// Depths are the context depths every model is measured at (spec section 3).
var Depths = []int{0, 8192, 32768}

// GGUF is a pinned GGUF model file.
type GGUF struct {
	Repository   string `json:"repository"`
	Revision     string `json:"revision"`
	File         string `json:"file"`
	SizeBytes    int64  `json:"size_bytes"`
	SHA256       string `json:"sha256"`
	Quantization string `json:"quantization"`
}

// MLX is a pinned MLX model repository. Parsed but not used by this CLI version.
type MLX struct {
	Repository string `json:"repository"`
	Revision   string `json:"revision"`
	SizeBytes  int64  `json:"size_bytes"`
}

// Model is one model in the standard set.
type Model struct {
	ID           string `json:"id"`
	Name         string `json:"name"`
	Architecture string `json:"architecture"`
	ParamsTotal  int64  `json:"params_total"`
	ParamsActive int64  `json:"params_active"`
	MaxContext   int    `json:"max_context"`
	GGUF         GGUF   `json:"gguf"`
	MLX          MLX    `json:"mlx"`
}

//go:embed models.json
var modelsJSON []byte

var models []Model

func init() {
	var f struct {
		SpecVersion string  `json:"spec_version"`
		Models      []Model `json:"models"`
	}
	if err := json.Unmarshal(modelsJSON, &f); err != nil {
		panic(fmt.Sprintf("spec: embedded models.json is invalid: %v", err))
	}
	if f.SpecVersion != Version {
		panic(fmt.Sprintf("spec: embedded models.json is for spec %q, want %q", f.SpecVersion, Version))
	}
	models = f.Models
}

// Models returns the standard models in spec order.
func Models() []Model {
	out := make([]Model, len(models))
	copy(out, models)
	return out
}

// ByID returns the standard model with the given short ID.
func ByID(id string) (Model, bool) {
	for _, m := range models {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

// BenchArgs returns the exact llama-bench arguments for one model at one depth
// (spec section 5). Automatic memory fitting (--fit-target) is off by default
// in llama-bench and must stay off, so it is never passed.
func BenchArgs(modelPath string, depth int) []string {
	return []string{
		"-m", modelPath,
		"-p", strconv.Itoa(PromptTokens),
		"-n", strconv.Itoa(GenTokens),
		"-d", strconv.Itoa(depth),
		"-r", strconv.Itoa(Repetitions),
		"-ngl", "999",
		"-fa", "on",
		"-ctk", "f16",
		"-ctv", "f16",
		"-b", "2048",
		"-ub", "512",
		"-o", "json",
		"-v",
	}
}
