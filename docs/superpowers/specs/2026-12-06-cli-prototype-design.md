# Isometron CLI Prototype: Design

*December 2026. Implements [spec v0.1](https://github.com/isometron/methodology/blob/main/spec-v0.1.md). Repo: `isometron/cli`.*

## Intent

Isometron's value is comparable, version-pinned local LLM speed numbers. The CLI is how those numbers get measured: it runs spec v0.1 on a machine and produces a result file that follows it exactly.

**This first version is for the maintainer only.** Its job is to let them measure their own MacBook (Apple Silicon) and rented NVIDIA GPUs on Linux, and later their Raspberry Pi, to produce seed data and the first flagship comparison post (M4 Max-class Mac vs 2x RTX 3090 vs a single 4090/5090). Installing by strangers and submitting results come later, once the platform exists.

The maintainer wants to be involved in development, so the work is built incrementally, in small pieces they can follow and review.

## Goals

- Run spec v0.1 with llama.cpp on: Apple Silicon Macs (Metal), Linux with NVIDIA GPUs (CUDA), including multi-GPU, and (after the first two work) Raspberry Pi (CPU).
- Download the pinned models (or use local copies), verify their SHA-256, and cache them.
- Write one self-contained result JSON per model per run, matching spec section 7, plus a readable summary.
- Flag CPU fallback and unstable runs.
- Ship as a single Go binary per platform via GitHub Releases.
- Warn when a newer CLI version exists.

## Non-Goals (for this version)

- MLX (the spec's supplementary Apple result). Added later; keeps Python out entirely.
- Submitting results, login, accounts.
- Downloading or installing llama.cpp for the user.
- Install script, Homebrew tap, PyPI wheels, macOS code signing.
- Ollama, vLLM, multi-user tests, Windows.
- The "faster than physically possible" check (platform-side; needs bandwidth data).
- Testing arbitrary (non-standard) model files.

## Anti-Goals

- **Numbers that differ from `llama-bench` run by hand with the same flags.** The CLI orchestrates; it never measures differently.
- **Silently deviating from the spec** (e.g. llama.cpp auto-moving layers to the CPU, flash attention silently off) without it showing in the result.
- **Leaking personal data** into result files (hostname, username, home paths, serials, IPs).
- **Downloading a 63 GB model that cannot fit** on the machine.
- **A third-party Go dependency** in the binary.

## Constraints

- Go, **standard library only** (no third-party modules). Build tooling (e.g. GoReleaser in CI) is fine.
- Targets: `darwin/arm64`, `linux/amd64`, `linux/arm64`.
- License: Apache-2.0 (existing).
- The maintainer works about 10 hours a week; prefer simple, obvious code over cleverness.
- Spec v0.1 is the source of truth for every measurement parameter.

## Approaches Considered

| Approach | Summary | Decision |
|---|---|---|
| **A. Orchestrate `llama-bench`** | Run `llama-bench` with the spec's flags, parse its JSON and log, add detection, checks, results and summary | **Chosen.** Least code; matches the spec's reference command; numbers line up with community `llama-bench` data |
| B. Drive `llama-server` and time API requests | Same approach would later serve Ollama/vLLM and multi-user tests | Rejected for now: measures something different (HTTP overhead, sampling), so numbers would not match `llama-bench` or the spec. Revisit for multi-user tests |
| C. Embed llama.cpp in the binary (cgo) | No separate llama.cpp install | Rejected: breaks cross-compilation, needs a build per GPU backend, ties every user to one llama.cpp version |

## Decisions

### Commands

```
isometron run [--models ID,ID,...] [--models-dir DIR] [--out DIR]
              [--llama-bench PATH] [--no-update-check] [--yes]
isometron models     # list standard models: ID, size, whether it fits, whether cached
isometron version    # CLI version and spec version
```

- `run` with no `--models` runs **every standard model that fits** the machine.
- Short model IDs: `qwen3-4b`, `qwen3.5-9b`, `gpt-oss-20b`, `qwen3.8-27b`, `gemma4-26b-a4b`, `gpt-oss-120b`.
- `--yes` answers prompts with the default (for scripted runs).

### Model list: built in from the methodology repo

- The methodology repo gains a machine-readable `spec/v0.1/models.json`. For each model: ID, display name, repository, revision, file name, size in bytes, SHA-256, total parameters, active parameters (MoE), and maximum context length. It lists both the GGUF files and the supplementary MLX files from spec section 6, since it is a spec file; this CLI version uses only the GGUF entries. *(Builder's call, settled in review.)*
- **Who writes it:** the builder, as the **first increment**, together with `result.schema.json`. Values not in the spec (exact byte sizes, maximum context length, total and active parameters) are looked up from the pinned Hugging Face revisions (the API's file listing and each model's `config.json`). The maintainer reviews both files in the methodology repo before any Go code depends on them, because the platform will later validate submissions against the schema. *(Builder's call, settled in review.)*
- The CLI embeds a copy at build time (Go `embed`). A CI check in `isometron/cli` fails if the embedded copy differs from the methodology repo's file.
- The spec's fixed values (depths 0/8192/32768, prompt 512, output 128, repetitions 5, configuration flags) are constants in the CLI, tagged with the spec version `0.1`.

### Hardware detection

| Platform | Source | Fields |
|---|---|---|
| macOS (Apple Silicon) | `sysctl` (`machdep.cpu.brand_string`, `hw.memsize`), `sw_vers` | Chip, unified memory, macOS version |
| Linux + NVIDIA | `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` (and CUDA version from `nvidia-smi`), `/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release`, `uname -r` | Each GPU's name and memory, GPU count, driver and CUDA versions, CPU, RAM, distro, kernel |
| Raspberry Pi | `/proc/device-tree/model`, plus the Linux fields | Board model, CPU, RAM, OS, kernel |

Nothing identifying is collected (no hostname, username, serial numbers, MAC or IP addresses).

### Fitting models to the machine

- **Usable memory:** on NVIDIA, the total VRAM across all GPUs; on Apple Silicon, about 75% of unified memory (macOS limits how much memory the GPU may use); on CPU-only machines, system RAM minus a margin.
- **A model fits** if its file size plus a margin for the 32K KV cache and runtime overhead is within usable memory. The exact margin is the builder's call; it must be conservative enough that the default run never downloads a model that cannot load at depth 0.
- `isometron models` shows the result for each model. Requesting a model that doesn't fit with `--models` asks for confirmation (default no).

### Model files

- **Lookup order:** `--models-dir` (or `ISOMETRON_MODELS_DIR`) for the pinned file name, then the cache `~/.cache/isometron/models/` (respecting `XDG_CACHE_HOME`), then download.
- **Download:** from the pinned revision (`https://huggingface.co/{repo}/resolve/{revision}/{file}`), resumable (HTTP range requests), with progress output. Check free disk space before starting.
- **Verify:** SHA-256 of every file before use, including files from `--models-dir`. A mismatch stops that model with a clear message; a mismatched file is never used.
- Hashing large files takes time; cache verification results (by path, size and modification time) so a verified file isn't re-hashed on every run.

### Running llama.cpp

- **Finding it:** `--llama-bench PATH`, else `llama-bench` on the `PATH`. Record its version and build commit.
- **One `llama-bench` call per model per depth**, so an out-of-memory failure at 32K records "did not fit" for that depth without losing the others. Each call:

  ```
  llama-bench -m FILE -p 512 -n 128 -d DEPTH -r 5 \
    -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -o json
  ```

  plus whatever flag disables llama.cpp's automatic memory fitting in the current version (the JSON shows `fit_target` and `fit_min_ctx`; the builder confirms the exact flag). The runtime must not quietly move layers to the CPU or shrink the context.
- **Warm-up** is `llama-bench`'s default warm-up run (not disabled).
- **Capture** the JSON from stdout and the full log from stderr.
- **Settings actually used:** `llama-bench`'s JSON reports some settings as requested (e.g. `n_gpu_layers: -1`, `flash_attn: -1`). The actual values come from the log: layers offloaded (e.g. "offloaded X/Y layers to GPU") and whether flash attention was enabled. The builder confirms the exact log lines against the current llama.cpp.
- **"Did not fit":** recorded when a depth exceeds the model's maximum context (checked before running), or when `llama-bench` fails with an out-of-memory or allocation error. **Any other failure** is recorded as an error with the log, not as "did not fit".
- **Results per depth:** from `samples_ts`, compute the median and standard deviation for PP (the test with `n_prompt` 512) and TG (the test with `n_gen` 128), and keep the 5 raw values.

### Checks

| Check | Rule | In the result | Shown to the user |
|---|---|---|---|
| CPU fallback | A supported GPU was detected but the backend is CPU-only or fewer than all layers were offloaded | `flags: ["cpu_fallback"]` | Loud warning during and after the run |
| Unstable | For any metric at any depth, standard deviation > 10% of the median | `warnings: ["unstable"]` | Warning in the summary |
| File hash mismatch | SHA-256 differs from `models.json` | No result written | Error |

### Result file

- One JSON file per model per run, saved to `--out` (default `./isometron-results/`), named `YYYYMMDD-HHMMSS_<model-id>.json`. Self-contained: it includes the raw log as a string.
- Fields follow spec section 7: run (spec version, CLI version, UTC timestamp), hardware, software (OS, kernel, driver, CUDA, runtime name, version, build commit, backend), model (ID, repository, revision, file, SHA-256, format, quantization), settings actually used, results per depth (PP and TG: median, standard deviation, 5 raw values, or `did_not_fit`, or `error`), flags, warnings, raw log.
- **Privacy scrubbing** before saving: replace the home directory path with `~` everywhere (log included); never record hostname or username.
- **The JSON Schema** for this format lives in the methodology repo as `spec/v0.1/result.schema.json`, versioned with the spec. It defines exact key names, types and nesting, including how `did_not_fit` and `error` are represented and where flags and warnings go. The platform will validate submissions against it later.
- **Validating against it without Go dependencies:** Go unit tests write sample result files from fixtures, and CI validates them with an external validator (`uvx check-jsonschema`). No JSON Schema library enters `go.mod`. *(Builder's call, settled in review.)*

### Summary output

After each model, and at the end, a table such as:

```
Apple M4 Max (64 GB) · llama.cpp b7xxx (Metal) · spec v0.1

Model            Depth    PP tok/s        TG tok/s
qwen3.8-27b      0        612 ± 4         24.1 ± 0.2
                 8K       540 ± 5         21.7 ± 0.1
                 32K      388 ± 3         16.9 ± 0.3
gpt-oss-120b     0        ...
                 32K      did not fit

Results saved to ./isometron-results/
```

### Update check

- On start, fetch the latest release from GitHub's releases API for `isometron/cli` (a version file on isometron.dev may replace it later). Every release has a small `metadata.json` asset, generated by the release workflow, containing `{"cli_version": "…", "spec_version": "…"}`; the CLI reads the latest release's `spec_version` from it. *(Builder's call, settled in review.)* Two-second timeout; result cached for 24 hours in `~/.cache/isometron/`; any failure is silent.
- If out of date at an interactive terminal: "This CLI is out of date: you have vX, and vY is available. Download: … Continue anyway? [y/N]". If the newer release uses a different spec version, say so ("Results from v0.1 won't be compared with v0.2 results").
- Not at an interactive terminal (scripts): print the warning and continue.
- Disabled by `--no-update-check` or `ISOMETRON_NO_UPDATE_CHECK=1`. Sends no data beyond the request; the README says so.

### Rented GPUs and the pinned llama.cpp build

- **Flagship runs use one pinned llama.cpp release on every machine** *(maintainer's decision)*, so every number in a comparison is an **exact match** (spec section 8). The pinned release tag is kept in one place in the repo, `scripts/llama-cpp-version` (initially the current release, v1.1.1, confirmed when the script is written), and changed deliberately.
- **On rented GPUs:** rent a Linux NVIDIA machine (RunPod or Vast.ai) with a CUDA development image, run `scripts/rented-gpu.sh`, copy results back with `scp`, shut the machine down. The script builds the pinned llama.cpp release from source with CUDA (`-DGGML_CUDA=ON`), downloads the CLI binary, and runs it with `--yes` and `--llama-bench` pointing at that build, so every rented run is identical. It does not use the official CUDA Docker image, which may be a different build.
- **On the Mac:** use the same pinned release: llama.cpp's official macOS arm64 release download for that tag, or a build from source at that tag. Not Homebrew, which may be a different build. The README documents both ways.
- The CLI itself does not enforce the pin (strangers may use any build within the spec's rules); it records the build so mismatches are visible.

### Releases

- **Replace the Python placeholder:** remove the Python package files and the PyPI publishing workflow from `isometron/cli` (it would fail on a Go release). The PyPI name stays reserved; PyPI wheels come back as a separate later step.
- Publishing a GitHub release tagged `vX.Y.Z` runs a workflow that builds the three binaries, generates SHA-256 checksums and `metadata.json` (CLI and spec version), and attaches them to the release. GoReleaser is the expected tool.
- The CLI's version is set at build time from the tag. The first Go release is **v0.1.0**.

### Testing

- Unit tests for parsing (`llama-bench` JSON and log lines, `nvidia-smi` output, `sysctl` output), statistics (median, standard deviation), checks, fit logic and privacy scrubbing, using recorded real outputs as fixtures (from the Mac first, then a rented GPU).
- Result-file output validated against `result.schema.json` in tests.
- CI runs `go vet`, the tests, and the `models.json` drift check on every push.
- Real runs on the Mac and a rented GPU are the acceptance test for each increment.

## Left to the Builder

- Go version (latest stable), package layout, internal naming.
- The exact fit margin, as long as it is conservative.
- Exact `llama-bench` flag for disabling automatic fitting, and the exact log lines for offload and flash attention, confirmed against the current llama.cpp.
- Download progress display and retry details.
- The order of increments, as long as each is small, testable on the maintainer's Mac, and Mac + rented NVIDIA come before the Pi.
