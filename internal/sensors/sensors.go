// Package sensors reads power, temperature and throttle state where the
// platform reports them without admin rights (spec v0.2 section 8), each
// labelled with its scope. Readings are supporting data, never compared.
package sensors

import (
	"context"
	"fmt"
	"os/exec"
	"time"
)

// Scopes: what a reading covers. A GPU card's power and a whole computer's
// power are different things, so every reading says which it is.
const (
	ScopeGPUCard       = "GPU card"
	ScopeWholeComputer = "whole computer"
	ScopeBoard         = "board"
	ScopeChip          = "chip"
)

// Reading is one sensor value. Device names the GPU on multi-GPU machines
// ("GPU 0"); it is empty otherwise.
type Reading struct {
	Device string
	Name   string // power, temperature, throttle_reasons, throttled
	Value  float64
	Unit   string // W, C, bitmask
	Scope  string
}

// commandTimeout bounds each sensor command, so a hung tool never holds up a run.
const commandTimeout = 5 * time.Second

// run runs a command and returns its output; tests replace it. When the
// command timed out or ctx ended, the error wraps the context's error.
var run = func(ctx context.Context, name string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, commandTimeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil && ctx.Err() != nil {
		return out, fmt.Errorf("%s: %w", name, ctx.Err())
	}
	return out, err
}

// Read returns every reading available on this machine: NVIDIA GPUs
// (nvidia-smi), a MacBook on AC power (ioreg) and a Raspberry Pi (vcgencmd).
// A source whose tool is missing, fails or prints something unexpected adds
// nothing. With no source it returns an empty, non-nil list: "not available".
func Read(ctx context.Context) []Reading {
	out := []Reading{}
	for _, source := range []func(context.Context) []Reading{nvidia, mac, pi} {
		out = append(out, source(ctx)...)
	}
	return out
}
