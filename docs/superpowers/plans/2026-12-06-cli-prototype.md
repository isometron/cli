# Isometron CLI Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Go CLI, `isometron`, that runs spec v0.1 with `llama-bench` on the maintainer's Apple Silicon Mac, rented Linux NVIDIA GPUs and a Raspberry Pi, and writes spec-conformant result files.

**Architecture:** The CLI orchestrates `llama-bench`; it never measures by itself. It detects hardware, picks and verifies pinned model files, runs one `llama-bench` call per model per depth, parses its JSON and verbose log, applies the spec's checks, and writes one self-contained JSON result per model. The model list and the result schema live in the methodology repo; the CLI embeds a copy of the model list.

**Tech Stack:** Go 1.27 (standard library only), GoReleaser v2 (release builds), GitHub Actions, `check-jsonschema` (CI only, via `uvx`).

**Spec:** `docs/superpowers/specs/2026-12-06-cli-prototype-design.md` (this repo), implementing `spec-v0.1.md` in `isometron/methodology`.

## How We Work (maintainer involvement)

The maintainer wants to build this together. **Every task ends with a checkpoint:** stop, show the maintainer what changed and the commands to try, and wait for their go-ahead before starting the next task. Tasks 1, 7, 9, 11 and 12 include steps only the maintainer can do (reviewing the contract, real runs, renting a GPU).

## Global Constraints

- Go module path: `github.com/isometron/cli`. Go **standard library only**; `go.mod` has no `require` lines.
- Build targets: `darwin/arm64`, `linux/amd64`, `linux/arm64`.
- Spec version constant: `"0.1"`. Depths `0, 8192, 32768`; prompt `512`; output `128`; repetitions `5`.
- `llama-bench` flags, exactly: `-m FILE -p 512 -n 128 -d DEPTH -r 5 -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -o json -v`. Never pass `--fit-target` (automatic fitting is off by default and must stay off). Never pass `--no-warmup`.
- Statistics: median of the 5 samples; **sample** standard deviation (n−1), matching `llama-bench`'s `stddev_ts`.
- Unstable: standard deviation > 10% of the median, for any metric at any depth.
- Never record hostname, username, serial numbers, MAC or IP addresses. Replace the home directory with `~` in every string written to a result file.
- Cache directory: `$XDG_CACHE_HOME/isometron` if set, else `~/.cache/isometron`. Models in `models/` under it.
- Default output directory: `./isometron-results/`. Result file name: `YYYYMMDD-HHMMSS_<model-id>.json` (UTC).
- Environment variables: `ISOMETRON_MODELS_DIR`, `ISOMETRON_NO_UPDATE_CHECK=1`.
- License: Apache-2.0.

## Review Focus

1. **Interrupted download** (Ctrl-C or network drop mid-file): the next run resumes from the partial file and still verifies the hash; a partial file is never used as complete. → Task 6, `TestDownloadResumesPartialFile`.
2. **A file in `--models-dir` with the right name but wrong contents:** refused with a clear message, never benchmarked, and never deleted (it's the user's file). → Task 6, `TestModelsDirHashMismatchIsRefused`.
3. **`llama-bench` missing, or an old build without `-d`:** a clear error naming what to install and the pinned build, before any download starts. → Task 7, `TestFindLlamaBenchMissing`, `TestRejectsBenchWithoutDepthFlag`.
4. **Home path in log lines we don't parse** (e.g. model path in an error message): still scrubbed to `~`. → Task 8, `TestScrubHomeInRawLog`.
5. **Not enough disk space for a requested model:** stops before downloading, stating required vs free space. → Task 6, `TestInsufficientDiskSpace`.

---

### Task 1: The contract: `models.json` and `result.schema.json` (methodology repo)

Work in `~/Documents/isometron-methodology`.

**Files:**
- Create: `spec/v0.1/models.json`
- Create: `spec/v0.1/result.schema.json`
- Create: `spec/v0.1/examples/result-example.json`
- Create: `.github/workflows/validate.yml`
- Modify: `README.md` (link the two files under "What the spec will cover")

**Interfaces:**
- Produces: `models.json` (embedded by Task 3) and `result.schema.json` (validated against in Tasks 8 and 9).

`models.json` shape:

```json
{
  "spec_version": "0.1",
  "models": [
    {
      "id": "qwen3-4b",
      "name": "Qwen3-4B-Instruct-2507",
      "architecture": "dense",
      "params_total": 0,
      "params_active": 0,
      "max_context": 0,
      "gguf": {"repository": "", "revision": "", "file": "", "size_bytes": 0, "sha256": "", "quantization": "Q4_K_M"},
      "mlx": {"repository": "", "revision": "", "size_bytes": 0}
    }
  ]
}
```

IDs, in spec order: `qwen3-4b`, `qwen3.5-9b`, `gpt-oss-20b`, `qwen3.8-27b`, `gemma4-26b-a4b`, `gpt-oss-120b`. `architecture` is `dense` or `moe`. `quantization` is `MXFP4` for the two gpt-oss models. Repository, revision, file and SHA-256 come from spec section 6 verbatim.

Result shape (the schema formalizes this; all keys required unless marked nullable):

```json
{
  "schema_version": "0.1",
  "spec_version": "0.1",
  "cli_version": "0.1.0",
  "measured_at": "2026-12-06T20:00:00Z",
  "hardware": {
    "os_family": "darwin|linux",
    "cpu": "Apple M4",
    "ram_bytes": 17179869184,
    "apple_chip": "Apple M4 | null",
    "board": "Raspberry Pi 5 Model B Rev 1.0 | null",
    "gpus": [{"name": "NVIDIA GeForce RTX 4090", "memory_bytes": 25769803776}]
  },
  "software": {
    "os": "macOS", "os_version": "26.6.2", "kernel": "string | null",
    "gpu_driver": "string | null", "cuda_version": "string | null",
    "runtime": {"name": "llama.cpp", "version": "1.1.1-dev", "build_number": 13034, "build_commit": "04a0341f2", "backend": "Metal"}
  },
  "model": {"id": "qwen3-4b", "repository": "", "revision": "", "file": "", "sha256": "", "format": "gguf", "quantization": "Q4_K_M"},
  "settings": {
    "gpu_layers_offloaded": 37, "gpu_layers_total": 37, "flash_attention": true,
    "kv_cache_type_k": "f16", "kv_cache_type_v": "f16",
    "batch_size": 2048, "ubatch_size": 512, "threads": 4, "split_mode": "layer"
  },
  "results": [
    {"depth": 0, "status": "ok",
     "pp": {"median_tps": 0.0, "stddev_tps": 0.0, "samples_tps": [0, 0, 0, 0, 0]},
     "tg": {"median_tps": 0.0, "stddev_tps": 0.0, "samples_tps": [0, 0, 0, 0, 0]}},
    {"depth": 32768, "status": "did_not_fit", "reason": "out of memory"},
    {"depth": 8192, "status": "error", "reason": "llama-bench exited with status 1"}
  ],
  "flags": [],
  "warnings": [],
  "raw_log": "string"
}
```

Schema rules: `status` is one of `ok`, `did_not_fit`, `error`; `pp`/`tg` required only when `ok`; `reason` required otherwise; `samples_tps` has exactly 5 items; `depth` is one of 0, 8192, 32768; `flags` items are from `["cpu_fallback"]`; `warnings` items are from `["unstable"]`; `settings` may be `null` when no depth ran. JSON Schema draft 2020-12.

- [x] **Step 1: Look up the missing values.** For each pinned GGUF and MLX revision: exact `size_bytes` from `https://huggingface.co/api/models/{repo}/tree/{revision}` (sum of `.safetensors` for MLX); `max_context` (`max_position_embeddings` or the equivalent) and parameter counts from the original model's `config.json` / model card. Record where each value came from in the commit message.
- [x] **Step 2: Write `models.json`, `result.schema.json`, and `examples/result-example.json`** (a realistic example using all three statuses).
- [x] **Step 3: Validate locally.**
  Run: `uvx check-jsonschema --schemafile spec/v0.1/result.schema.json spec/v0.1/examples/result-example.json && python3 -m json.tool spec/v0.1/models.json >/dev/null`
  Expected: `ok -- validation done`, no JSON errors.
- [x] **Step 4: Add `validate.yml`** running Step 3's command on every push.
- [x] **Step 5: Checkpoint (maintainer).** Walk the maintainer through both files; this is the contract the platform will validate submissions against. Apply their changes.
- [x] **Step 6: Commit and push** (`Add machine-readable model list and result schema for spec v0.1`).

---

### Task 2: Go project in place of the Python placeholder

**Files:**
- Delete: `pyproject.toml`, `src/`, `.github/workflows/release.yml`
- Create: `go.mod`, `main.go`, `internal/version/version.go`, `internal/cli/cli.go`, `internal/cli/cli_test.go`, `.github/workflows/ci.yml`
- Modify: `.gitignore` (Go entries; drop Python ones), `README.md` (Go build-from-source instructions; status unchanged)

**Interfaces:**
- Produces: `version.Version string` (default `"dev"`, overridden with `-ldflags "-X github.com/isometron/cli/internal/version.Version=0.1.0"`); `version.SpecVersion = "0.1"`; `cli.Main(args []string, stdout, stderr io.Writer) int` dispatching subcommands `run`, `models`, `version` (unknown command → usage on stderr, exit 2).

- [x] **Step 1: Write the failing test** `TestVersionCommand`: `cli.Main([]string{"version"}, &out, &errb)` returns 0 and `out` equals `"isometron dev (spec v0.1)\n"`. `TestUnknownCommand`: `cli.Main([]string{"nope"}, ...)` returns 2 and stderr contains `usage: isometron`.
- [x] **Step 2: Run** `go test ./...` — Expected: FAIL (package missing).
- [x] **Step 3: Implement** `go.mod` (`go 1.27`), `version.go`, `cli.Main` (stdlib `flag` with one `FlagSet` per subcommand), `main.go` calling `os.Exit(cli.Main(os.Args[1:], os.Stdout, os.Stderr))`. `run` and `models` print `not implemented yet` and return 1 for now.
- [x] **Step 4: Run** `go test ./... && go vet ./... && go run . version` — Expected: PASS; prints `isometron dev (spec v0.1)`.
- [x] **Step 5: Add `ci.yml`**: on push and pull request, two jobs:
  - `test`: `go vet ./...` and `go test ./...` on a matrix of `macos-latest` (darwin/arm64), `ubuntu-latest` (linux/amd64) and `ubuntu-24.04-arm` (linux/arm64).
  - `cross-build`: on `ubuntu-latest`, `CGO_ENABLED=0 GOOS=$os GOARCH=$arch go build -o /dev/null .` for `darwin/arm64`, `linux/amd64` and `linux/arm64`.
  Expected after pushing: all jobs green on GitHub.
- [x] **Step 6: Checkpoint (maintainer):** run `go run . version` on the Mac; walk through the layout.
- [x] **Step 7: Commit** (`Replace Python placeholder with Go module`).

---

### Task 3: Embedded spec and the `models` list

**Files:**
- Create: `internal/spec/spec.go`, `internal/spec/models.json` (copy of methodology `spec/v0.1/models.json`), `internal/spec/spec_test.go`
- Modify: `internal/cli/cli.go`, `.github/workflows/ci.yml` (drift check)

**Interfaces:**
- Produces, in package `spec`:
  - `type GGUF struct { Repository, Revision, File, SHA256, Quantization string; SizeBytes int64 }`
  - `type Model struct { ID, Name, Architecture string; ParamsTotal, ParamsActive int64; MaxContext int; GGUF GGUF }` (MLX entries are parsed but unused)
  - `func Models() []Model` (spec order), `func ByID(id string) (Model, bool)`
  - Constants: `Version = "0.1"`, `PromptTokens = 512`, `GenTokens = 128`, `Repetitions = 5`; `var Depths = []int{0, 8192, 32768}`
  - `func BenchArgs(modelPath string, depth int) []string` returning the exact flag list from Global Constraints.

- [x] **Step 1: Write the failing tests:** `TestModelsLoaded` (6 models; first ID `qwen3-4b`, last `gpt-oss-120b`); `TestByID` (`gpt-oss-20b` has Quantization `MXFP4`; unknown ID returns false); `TestBenchArgs` (`BenchArgs("/m.gguf", 8192)` equals `[]string{"-m","/m.gguf","-p","512","-n","128","-d","8192","-r","5","-ngl","999","-fa","on","-ctk","f16","-ctv","f16","-b","2048","-ub","512","-o","json","-v"}`).
- [x] **Step 2: Run** `go test ./internal/spec/` — Expected: FAIL.
- [x] **Step 3: Implement** with `//go:embed models.json`; panic at init if the embedded file fails to parse (a build-time bug, not a user error).
- [x] **Step 4: Wire `isometron models`** to print ID, name, size in GB (one decimal) per model. Fit and cached columns come in Task 5.
- [x] **Step 5: Add the drift check** to `ci.yml`: `curl -sfL https://raw.githubusercontent.com/isometron/methodology/main/spec/v0.1/models.json | diff - internal/spec/models.json`.
- [x] **Step 6: Run** `go test ./... && go run . models` — Expected: PASS; 6 rows.
- [x] **Step 7: Checkpoint (maintainer).** **Step 8: Commit** (`Embed spec v0.1 model list`).

---

### Task 4: Hardware detection (macOS and Linux + NVIDIA)

**Files:**
- Create: `internal/hw/hw.go`, `internal/hw/darwin.go`, `internal/hw/linux.go`, `internal/hw/parse.go`, `internal/hw/parse_test.go`, `internal/hw/testdata/` (fixtures)

**Interfaces:**
- Produces, in package `hw`:
  - `type GPU struct { Name string; MemoryBytes int64 }`
  - `type Machine struct { OSFamily, OS, OSVersion, Kernel, CPU, AppleChip, Board, GPUDriver, CUDAVersion string; RAMBytes int64; GPUs []GPU }` (empty strings serialize as `null` in Task 8)
  - `func Detect() (Machine, error)` (build-tagged per OS; runs the commands from the design's detection table)
  - Pure parsers, tested with fixtures: `ParseNvidiaSMI(csv string) (gpus []GPU, driver string, err error)` for `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits` (memory in MiB); `ParseCUDAVersion(nvidiaSMIOutput string) string` (from the `CUDA Version: X.Y` header); `ParseMeminfo(s string) int64` (`MemTotal` kB → bytes); `ParseCPUInfo(s string) string` (`model name`, falling back to `Model` / `Hardware` lines on ARM); `ParseOSRelease(s string) (name, version string)`.
  - `func (m Machine) Summary() string`, e.g. `Apple M4 (16 GB)` or `2x NVIDIA GeForce RTX 3090 (24 GB each)`.

- [x] **Step 1: Capture fixtures.** From this Mac: `sysctl -n machdep.cpu.brand_string hw.memsize` and `sw_vers`. For NVIDIA (no GPU yet): write fixture text in the documented `nvidia-smi` formats for one RTX 4090 and two RTX 3090s; Task 11 replaces them with real captures.
- [x] **Step 2: Write failing tests** for each parser. Exact assertions include: two-GPU CSV `NVIDIA GeForce RTX 3090, 24576, 570.86.15` (twice) → 2 GPUs, `MemoryBytes == 25769803776`, driver `570.86.15`; `MemTotal: 16253484 kB` → `16643567616`; `Summary()` of the M4 machine → `Apple M4 (16 GB)`.
- [x] **Step 3: Run** `go test ./internal/hw/` — Expected: FAIL. **Step 4: Implement.** **Step 5: Run** — Expected: PASS.
- [x] **Step 6: Show the machine line** at the top of `isometron models` (`Machine: Apple M4 (16 GB), macOS 26.6.2`).
- [x] **Step 7: Checkpoint (maintainer):** confirm the Mac line is correct. **Step 8: Commit** (`Detect hardware on macOS and Linux + NVIDIA`).

---

### Task 5: Which models fit

**Files:**
- Create: `internal/fit/fit.go`, `internal/fit/fit_test.go`
- Modify: `internal/cli/cli.go` (`models` columns)

**Interfaces:**
- Consumes: `hw.Machine`, `spec.Model`.
- Produces: `func UsableMemory(m hw.Machine) int64` and `func Fits(model spec.Model, usable int64) bool`.

Rules (the design leaves the margin to the builder; these are the values):
- Usable memory: NVIDIA → sum of `GPUs[].MemoryBytes`; Apple (`AppleChip != ""`) → `RAMBytes * 3 / 4`; otherwise → `RAMBytes − 2 GiB` (floor 0).
- Fits if `size_bytes * 11 / 10 + 1 GiB <= usable`.

- [x] **Step 1: Failing tests:** M4 16 GB (`RAMBytes = 17179869184`) → usable `12884901888`; fits `qwen3-4b` and `qwen3.5-9b`, not `gpt-oss-20b`. Two RTX 3090s → fits `qwen3.8-27b`, not `gpt-oss-120b`. CPU-only 8 GiB Pi → fits `qwen3-4b` only.
- [x] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [x] **Step 5:** `isometron models` gains `fits` (`yes`/`no`) and `cached` (`yes`/`no`; always `no` until Task 6) columns.
- [x] **Step 6: Checkpoint (maintainer). Step 7: Commit** (`Decide which models fit the machine`).

---

### Task 6: Getting model files (lookup, download, verify)

**Files:**
- Create: `internal/modelfiles/modelfiles.go`, `internal/modelfiles/download.go`, `internal/modelfiles/verify.go`, `internal/modelfiles/modelfiles_test.go`
- Modify: `internal/cli/cli.go` (`run` prepares files, then prints `benchmarking not implemented yet` for each)

**Interfaces:**
- Consumes: `spec.Model`.
- Produces:
  - `func CacheDir() string` (see Global Constraints)
  - `func Locate(m spec.Model, modelsDir string) (path string, ok bool, err error)` — checks `modelsDir/<file>` then `CacheDir()/models/<file>`; verifies SHA-256; `ok=false, err=nil` when absent; `err` is a `*HashMismatchError{Path, Want, Got string}` on mismatch.
  - `func Download(ctx context.Context, m spec.Model, progress io.Writer) (path string, err error)` — `https://huggingface.co/{repo}/resolve/{revision}/{file}` into `CacheDir()/models/<file>.part`, resuming with a `Range` header, renamed into place only after the hash matches.
  - Verification cache: `CacheDir()/verified.json` mapping absolute path → `{size, mtime_unix, sha256}`; a file whose size and mtime match a cached entry with the right hash is not re-hashed.
  - `func CheckDiskSpace(dir string, need int64) error` (uses `syscall.Statfs`).
- `--models-dir` flag and `ISOMETRON_MODELS_DIR` (flag wins). `--models ID,ID` selects models; unknown IDs are an error listing valid IDs; requesting a model that doesn't fit asks `Model X likely won't fit (needs ~N GB, you have M GB usable). Continue? [y/N]`.

- [x] **Step 1: Failing tests** using an `httptest.Server` serving a 1 MiB file and a fake `spec.Model` with its real hash (set `CacheDir` via `XDG_CACHE_HOME` to `t.TempDir()`): `TestDownloadVerifies`; `TestDownloadResumesPartialFile` (pre-write the first 300 KiB to `.part`; server must receive `Range: bytes=307200-`; final hash matches); `TestDownloadHashMismatchLeavesNoFile`; `TestModelsDirHashMismatchIsRefused` (returns `*HashMismatchError`; file still exists afterwards); `TestVerifiedCacheSkipsRehash`; `TestInsufficientDiskSpace` (need > free → error mentions both sizes in GB).
- [x] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [x] **Step 5: Real check (Mac):** `go run . run --models qwen3-4b` downloads 2.50 GB, verifies, and a second run reports it cached without re-hashing.
- [x] **Step 6: Checkpoint (maintainer). Step 7: Commit** (`Download and verify pinned model files`).

---

### Task 7: Running `llama-bench` and parsing its output

**Files:**
- Create: `internal/bench/bench.go`, `internal/bench/parse.go`, `internal/bench/stats.go`, `internal/bench/bench_test.go`, `internal/bench/testdata/` (real captures)
- Create: `scripts/llama-cpp-version` containing the pinned build tag (e.g. `b13034`; confirm the newest at the time)

**Interfaces:**
- Consumes: `spec.BenchArgs`, `spec.Depths`.
- Produces, in package `bench`:
  - `func Find(explicit string) (path string, err error)` — `--llama-bench` flag, else `exec.LookPath("llama-bench")`; error text names the pinned build and links the llama.cpp releases page.
  - `type Build struct { Version string; Number int; Commit string }` and `func Probe(path string) (Build, error)` — runs `llama-bench --version`, parses e.g. `version: 1.1.1-dev (build 13034, commit 04a0341f2)`; also confirms `--help` lists `-d, --n-depth` (else error: build too old).
  - `type Metric struct { MedianTPS, StddevTPS float64; SamplesTPS []float64 }`
  - `type DepthResult struct { Depth int; Status string /* ok|did_not_fit|error */; Reason string; PP, TG *Metric }`
  - `type Observed struct { Backend string; LayersOffloaded, LayersTotal int; FlashAttention bool; TypeK, TypeV string; Batch, UBatch, Threads int; SplitMode string }`
  - `func RunModel(ctx context.Context, benchPath, modelPath string, maxContext int) (results []DepthResult, observed *Observed, rawLog string, err error)` — one `llama-bench` call per depth; pre-check `depth + 512 + 128 > maxContext` → `did_not_fit` with reason `exceeds model max context` (no call).
  - `func ParseBenchJSON(stdout []byte) (pp, tg Metric, backend string, err error)` — PP is the entry with `n_prompt == 512 && n_gen == 0`; TG is `n_prompt == 0 && n_gen == 128`; metrics computed from `samples_ts`.
  - `func ParseLog(stderr string) Observed` — layers offloaded/total and actual flash-attention state from the verbose log lines confirmed in Step 1.
  - `func IsOutOfMemory(stderr string) bool` — case-insensitive match on the out-of-memory messages confirmed in Step 1 (expected to include `out of memory` and `failed to allocate`).
  - `func Median(xs []float64) float64`, `func SampleStddev(xs []float64) float64`.

- [x] **Step 1: Capture real outputs** with the pinned official build (`llama-<tag>-bin-macos-arm64.tar.gz` from the llama.cpp releases; run `xattr -d com.apple.quarantine` on its binaries if macOS blocks them): (a) a normal run of `qwen3-4b` at depth 0 with `BenchArgs` → save stdout to `testdata/ok.json` and stderr to `testdata/ok.log`; (b) a deliberate out-of-memory run (`qwen3-4b` with `-d 200000`) → `testdata/oom.log`. Identify the exact offload, flash-attention and out-of-memory lines and note them at the top of `parse.go`.
- [x] **Step 2: Failing tests:** `TestMedianAndStddev` (`[6863.1, 7147.55, 7136.37, 7115.79, 7237.21]` → median `7136.37`, sample stddev within 0.001 of `140.340031`); `TestParseBenchJSON` (from `ok.json`); `TestParseLog` (from `ok.log`: offloaded == total, flash attention true); `TestIsOutOfMemory` (`oom.log` true; `ok.log` false); `TestMaxContextPrecheck` (`maxContext = 8192` → depths 8192 and 32768 are `did_not_fit` without calling the binary); `TestFindLlamaBenchMissing`; `TestRejectsBenchWithoutDepthFlag` (fake binary script whose `--help` lacks `--n-depth`); `TestNonOOMFailureIsError` (fake binary exiting 1 with unrelated stderr → `error`, reason includes the exit status).
- [x] **Step 3: Run** — FAIL. **Step 4: Implement.** **Step 5: Run** — PASS.
- [x] **Step 6: Checkpoint (maintainer):** walk through the captured log lines and why each was chosen. **Step 7: Commit** (`Run llama-bench per depth and parse results`).

---

### Task 8: Checks, result file and privacy scrubbing

**Files:**
- Create: `internal/result/result.go`, `internal/result/scrub.go`, `internal/result/checks.go`, `internal/result/result_test.go`, `internal/result/testdata/`
- Modify: `.github/workflows/ci.yml` (schema validation)

**Interfaces:**
- Consumes: `hw.Machine`, `spec.Model`, `bench.Build`, `bench.DepthResult`, `bench.Observed`, `version.Version`.
- Produces, in package `result`:
  - Go structs mirroring Task 1's result shape exactly (JSON tags = schema keys; empty strings → `null` via pointer fields).
  - `func New(machine hw.Machine, model spec.Model, build bench.Build, observed *bench.Observed, results []bench.DepthResult, rawLog string, home string, now time.Time) Result` — applies checks and scrubbing.
  - `func Checks(machine hw.Machine, observed *bench.Observed, results []bench.DepthResult) (flags, warnings []string)` — `cpu_fallback` if `len(machine.GPUs) > 0 || machine.AppleChip != ""` and (`observed.Backend` is CPU-only or `LayersOffloaded < LayersTotal`); `unstable` per Global Constraints.
  - `func Scrub(s, home string) string` — replaces every occurrence of `home` with `~`.
  - `func Write(r Result, outDir string) (path string, err error)` — file name per Global Constraints; creates `outDir`.

- [x] **Step 1: Failing tests:** `TestCPUFallbackFlag`; `TestUnstableWarning` (TG samples `[10, 10, 10, 10, 13]` → `unstable`; `[10, 10.1, 9.9, 10, 10]` → none); `TestScrubHomeInRawLog` (`"/Users/dylan/x.gguf failed"` with home `/Users/dylan` → `"~/x.gguf failed"`, including in model-path fields); `TestNoHostnameOrUser` (serialized JSON contains neither `os.Hostname()` nor the current username); `TestWriteFileName` (`2026-12-06T20:01:02Z`, `qwen3-4b` → `20261206-200102_qwen3-4b.json`); `TestGoldenResult` writes `testdata/out/result-ok.json` and `result-mixed.json` (one `ok`, one `did_not_fit`, one `error`).
- [x] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [x] **Step 5: CI schema validation:** after `go test`, run `uvx check-jsonschema --schemafile https://raw.githubusercontent.com/isometron/methodology/main/spec/v0.1/result.schema.json internal/result/testdata/out/*.json`. Run it locally too — Expected: `ok -- validation done`.
- [x] **Step 6: Checkpoint (maintainer). Step 7: Commit** (`Write scrubbed, schema-valid result files`).

---

### Task 9: End-to-end `run` with summary (first real benchmark)

**Files:**
- Create: `internal/summary/summary.go`, `internal/summary/summary_test.go`
- Modify: `internal/cli/cli.go` (full `run` flow)

**Interfaces:**
- Consumes: everything above.
- Produces: `func summary.Table(machine hw.Machine, build bench.Build, rows []summary.Row) string`, `type Row struct { ModelID string; Results []bench.DepthResult }`.

`run` flow: detect hardware → select models (`--models`, else all that fit) → find and probe `llama-bench` → for each model: locate or download → `RunModel` → `result.New` → `result.Write` → print that model's rows → at the end print the full table, any flags/warnings, and `Results saved to <dir>`. Flags: `--models`, `--models-dir`, `--out` (default `./isometron-results`), `--llama-bench`, `--no-update-check`, `--yes`. A `cpu_fallback` flag prints a boxed warning immediately.

- [x] **Step 1: Failing test** `TestTableFormat`: header `Apple M4 (16 GB) · llama.cpp 1.1.1-dev b13034 (Metal) · spec v0.1`; a row with PP `612.4 ± 3.9` formats as `612 ± 4`; a `did_not_fit` depth prints `did not fit`; depth labels `0`, `8K`, `32K`.
- [x] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [x] **Step 5: First real benchmark (maintainer, Mac):** `go run . run --models qwen3-4b,qwen3.5-9b --llama-bench <pinned build>/llama-bench`. Expected: both models measured at 0/8K/32K (or `did not fit` at 32K), two result files, and `uvx check-jsonschema --schemafile <methodology schema> isometron-results/*.json` passes. Compare one depth by hand with `llama-bench` run directly with the same flags; medians must agree within run-to-run noise.
- [x] **Step 6: Checkpoint (maintainer):** review the numbers and a result file together. **Step 7: Commit** (`Run the full benchmark with a summary table`).

---

### Task 10: Update check, prompts, run progress and build-mismatch warning

Added after the first real run (Task 9): a model can spend over an hour showing only "benchmarking…", and a llama-bench found on PATH (e.g. Homebrew's build 12359) was used instead of the pinned build with only a one-line note.

**Files:**
- Create: `internal/update/update.go`, `internal/update/update_test.go` (`internal/prompt` already exists from Task 6)
- Modify: `internal/cli/cli.go`, `internal/cli/run.go`, `internal/bench/bench.go`

**Interfaces:**
- Produces:
  - `func update.Check(ctx context.Context, current string, apiBase string, cacheDir string, now time.Time) (*update.Notice, error)` with `type Notice struct { Latest, LatestSpec, URL string }`; `nil` when up to date. Reads `GET {apiBase}/repos/isometron/cli/releases/latest`, then that release's `metadata.json` asset (`{"cli_version","spec_version"}`). Two-second timeout; result cached in `cacheDir/update.json` for 24 hours; every error returns `nil, nil` (silent). Skipped when `current == "dev"`.
  - `func prompt.Confirm(in io.Reader, out io.Writer, question string, interactive, assumeYes bool, defaultYes bool) bool` — non-interactive or `--yes` returns the default without reading input.
  - Interactive = stdin is a terminal (`os.Stdin.Stat()` has `ModeCharDevice`).
  - **Run progress:** `bench.RunModel` takes a final `progress func(depth int, done *DepthResult)` argument (nil allowed), called with `done == nil` when a depth starts and with its result when it ends. `run` prints one line per event, e.g. `qwen3-4b: depth 32K started (14:05)` and `qwen3-4b: depth 32K done in 24m10s: PP 210 ± 2, TG 28.4 ± 0.1` (or `did not fit` / `error: …`), plus once per model a rough note that 32K takes the longest.
  - **Build mismatch:** when the probed build isn't `bench.PinnedBuild`, `run` prints a boxed warning before any download, then asks `Continue with llama.cpp b{N} anyway? [y/N]` (default no). Non-interactive or `--yes` takes the default and stops with exit 1, naming `--llama-bench` and the pinned build's download page.

Messages (exact):
- Build mismatch box: `WARNING: this is llama.cpp b{N}; spec v0.1 flagship results use {PinnedBuild}.` / `Results from different builds may not be comparable.` / `Install {PinnedBuild} from {releasesURL} and pass --llama-bench PATH.`
- `This CLI is out of date: you have v{current}, and v{latest} is available.`
- `Download: {url}`
- When `LatestSpec != spec.Version`: `The new version uses spec v{LatestSpec}. Results from v{spec.Version} won't be compared with v{LatestSpec} results.`
- `Continue with v{current} anyway? [y/N]` (non-interactive: print the warning, then `Continuing (non-interactive).`)

- [x] **Step 1: Failing tests** with an `httptest.Server`: newer version → notice; same version → nil; server timeout (sleep 3 s) → nil within ~2 s; cached result within 24 h → no HTTP request; different spec version → `LatestSpec` set; `ISOMETRON_NO_UPDATE_CHECK=1` and `--no-update-check` skip the request. `prompt.Confirm` tests for interactive `y`, interactive empty (default), and non-interactive. `TestRunModelReportsProgress` (fake llama-bench: 6 events in order 0 start, 0 done, 8K start, …; a depth skipped for max context reports only its done event). `TestRunStopsOnUnpinnedBuild` (fake llama-bench reporting build 12359, non-interactive: warning printed, exit 1, nothing downloaded).
- [x] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [x] **Step 5: README:** add an "Update check" note: what it requests, that it sends nothing about the user, and how to turn it off.
- [x] **Step 6: Checkpoint (maintainer). Step 7: Commit** (`Warn when a newer CLI exists`).

---

### Task 11: Releases (GoReleaser) and v0.1.0-rc.1

Decided with the maintainer (2026-12-07): tag **`v0.1.0-rc.1`** on this branch as a **draft pre-release** (the maintainer clicks Publish), so Tasks 12–13 have a real binary to download. The final **`v0.1.0`** is tagged on main after the squash merge, so the tagged commit is in main's history. macOS binaries stay unsigned for now; the README documents the Gatekeeper workaround.

**Files:**
- Create: `.goreleaser.yaml`, `.github/workflows/release.yml`
- Modify: `README.md` (status line; install from a release: download, `chmod +x`, `xattr -d com.apple.quarantine` note for browser downloads)

**Interfaces:**
- Produces: release assets `isometron_<version>_darwin_arm64.tar.gz`, `isometron_<version>_linux_amd64.tar.gz`, `isometron_<version>_linux_arm64.tar.gz`, `checksums.txt`, `metadata.json` (`{"cli_version":"<version>","spec_version":"0.1"}`). Version injected via `-ldflags -X github.com/isometron/cli/internal/version.Version={{.Version}}`; `CGO_ENABLED=0`. Releases are drafts; tags with a `-` suffix are marked pre-release.

- [x] **Step 1: Write `.goreleaser.yaml`** (GoReleaser v2) for the three targets; `release.extra_files` includes `metadata.json`, generated by the workflow before GoReleaser runs; `release.draft: true`, `release.prerelease: auto`.
- [x] **Step 2: Verify locally:** `goreleaser release --snapshot --clean` (install with `brew install goreleaser` if needed). Expected: three archives in `dist/`; `dist/*darwin_arm64*/isometron version` prints the snapshot version and `(spec v0.1)`.
- [x] **Step 3: Write `release.yml`:** on tag push `v*`, checkout with full history, set up Go, write `metadata.json`, run `goreleaser release --clean` with `GITHUB_TOKEN`. Update the README.
- [x] **Step 4: Tag and push `v0.1.0-rc.1`** (approved by the maintainer).
- [x] **Step 5: Verify the draft release:** `gh release download v0.1.0-rc.1` the darwin archive and `checksums.txt`, check the checksum, run `./isometron version` → `isometron 0.1.0-rc.1 (spec v0.1)`; run `./isometron models`; confirm `metadata.json` content. (The update-notice check against the real API moves to the final `v0.1.0`, because GitHub's "latest release" skips drafts and pre-releases.)
- [x] **Step 6: Checkpoint (maintainer):** review the draft release page and click Publish. **Step 7: Commit** (`Release builds with GoReleaser`).

---

### Task 12: Rented NVIDIA GPU runs

**Files:**
- Create: `scripts/rented-gpu.sh`
- Modify: `README.md` (rented-GPU section), `internal/hw/testdata/` (real `nvidia-smi` captures)

Decided with the maintainer (2026-12-07): the single-GPU run uses **RunPod Community Cloud, one RTX 4090**; the multi-GPU run also uses **RunPod**, on 2x RTX 5090 (3090s and 4090s were out of capacity on 2026-12-09) (maintainer, 2026-12-08: stay on RunPod unless another provider saves a lot). Terminate (not stop) machines afterwards: disk is billed while stopped.

**Interfaces:**
- Consumes: `scripts/llama-cpp-version` (Task 7), the `v0.1.0-rc.1` release (Task 11); `v0.1.0-rc.2` after Step 3c; `v0.1.0-rc.3` after Step 3e.
- `scripts/rented-gpu.sh [--models ID,ID] [--version vX]`: reads the pinned tag; downloads `llama-<tag>-bin-ubuntu-cuda-12.8-x64.tar.gz` and its `cudart-…` runtime libraries from the llama.cpp release (CUDA 12.8 build for driver compatibility) and unpacks them; if that download fails, builds the tag from source with `-DGGML_CUDA=ON`; downloads the **pinned** `isometron` linux_amd64 release (default `v0.1.0-rc.2` since Step 3c, not "latest": GitHub's latest skips pre-releases) and verifies it against `checksums.txt`; saves a host record (`nvidia-smi -q` with PCIe link and power limits, `lscpu`, `free`, the container's cgroup memory limit, provider pod/instance IDs from the environment) next to the results; runs `isometron run --yes --llama-bench <path> [--models …]`; prints the `scp` command to copy the results home. `set -euo pipefail`; idempotent (skips steps already done). Works in `/workspace` when it exists (RunPod's volume), else `$HOME`.

- [x] **Step 1: Write the script** and run `shellcheck scripts/rented-gpu.sh` — Expected: no warnings.
- [x] **Step 2: Real run (maintainer rents the GPU):** a single RTX 4090 on RunPod Community Cloud with an Ubuntu + CUDA image and a driver for CUDA ≥ 12.8; copy the script over and run it inside `tmux` with `--models qwen3-4b`. Expected: result file with backend `CUDA`, offloaded == total, no `cpu_fallback`. Check whether the CLI's memory figure is the host's RAM or the container's limit (compare with the host record).
- [x] **Step 3: Capture** `nvidia-smi` and `nvidia-smi --query-gpu=…` output from the machine into `internal/hw/testdata/`, replacing Task 4's hand-written fixtures; re-run `go test ./internal/hw/` — Expected: PASS (fix parsers if real output differs).
- [x] **Step 3b: Fixes from the real 4090 run (2026-12-08):** download progress clears the line on each redraw (`TestProgressLineClearsRestOfLine`); `run` warns up front when the downloads won't all fit on disk (`modelfiles.DownloadSize`, `FreeBytes`, `TestDiskSpaceWarning`); on Linux, RAM is the container's cgroup limit when smaller than the host's (`ParseCgroupMemoryLimit`, `EffectiveRAM`); `rented-gpu.sh` keeps models on the work volume, warns under 60 GB free, extracts with `--no-same-owner`, and says to run `scp` on your own computer.
- [x] **Step 3c: Cut `v0.1.0-rc.2`** (maintainer approved, draft) with the 3b fixes; the script and README default to it. Verify the draft like Task 11 Step 5; maintainer publishes.
- [x] **Step 3d: Clearer failure reasons (from the 2x 5090 run, 2026-12-09):** a crashed llama-bench reads `llama-bench crashed (signal: aborted): CUDA error: an illegal memory access was encountered` instead of `exited with status -1`; exit-status failures also append llama.cpp's error line (`bench.ErrorLine`: backend error or GGML_ASSERT first, then any error/failed line, cut to 200 characters). Tests: `TestCrashNamesSignalAndErrorLine` (fixture `cuda-illegal-access.log` from the real run), `TestErrorLine`, `TestNonOOMFailureIsError`.
- [x] **Step 3e: Cut `v0.1.0-rc.3`** (maintainer approved, draft) with the 3d fix; the script and README default to it, and the README fetches the script from the release tag (it isn't on `main` until the merge). Verify the draft like Task 11 Step 5; maintainer publishes.
- [ ] **Step 4: Multi-GPU (RunPod pod with 2x RTX 5090, 80 GB volume):** confirm `hardware.gpus` lists both, `settings.split_mode` is `layer`, and every layer is offloaded. gpt-oss-120b still does not fit (64 GB usable < ~71 GB needed), so the same 5 models run. **Deferred (maintainer, 2026-12-09):** two 2x 5090 pods both failed with `CUDA error: an illegal memory access` on GPU 1. GPU 1 failed alone too; GPU 0 alone worked. The CLI side was correct (both GPUs listed, layers split 0-18 / 19-35). Next time: check GPU 1 with PyTorch to tell the host apart from our llama.cpp build, or use a different pair (A5000, L40S).
- [x] **Step 5: Checkpoint (maintainer):** shut the machine down; review results. **Step 6: Commit** (`Script rented NVIDIA GPU runs`); cut `v0.1.1` if parser fixes were needed.

---

### Task 13: Raspberry Pi (CPU)

**Files:**
- Modify: `internal/hw/linux.go`, `internal/hw/parse.go`, `internal/hw/parse_test.go`, `internal/hw/testdata/` (real Pi captures), `README.md` (Pi section)

**Interfaces:**
- Produces: `func ParseDeviceTreeModel(b []byte) string` (trims the trailing NUL), used by `Detect()` to set `Machine.Board` from `/proc/device-tree/model`.

- [x] **Step 1: Capture on the Pi:** `/proc/device-tree/model`, `/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release`.
- [x] **Step 2: Failing tests:** `ParseDeviceTreeModel([]byte("Raspberry Pi 5 Model B Rev 1.0\x00"))` → `Raspberry Pi 5 Model B Rev 1.0`; `Summary()` for the Pi fixture → `Raspberry Pi 5 Model B Rev 1.0 (8 GB, CPU)`; `Checks` on a CPU-only machine never sets `cpu_fallback`.
- [x] **Step 3: Run** — FAIL. **Step 4: Implement.** **Step 5: Run** — PASS. (Real Pi: Raspberry Pi 5 Model B **Rev 1.1**, 8 GB, Raspberry Pi OS on Debian 13 trixie, so the tests expect Rev 1.1 and Debian 13. The real cpuinfo replaces the hand-written `cpuinfo-arm.txt`, serial zeroed. `cpu_fallback` on a CPU-only machine was already covered by `TestCPUFallbackFlag`.)
- [x] **Step 6a: Out-of-memory kills are `did_not_fit` (from the Pi run, 2026-12-09):** at 32K the kernel OOM-killed llama-bench (SIGKILL, no message), recorded as `error`. Now a SIGKILL while the run isn't cancelled is `did_not_fit` / `out of memory (killed by the system)` (`TestKilledBySystemIsDidNotFit`, `TestCancelledRunIsNotDidNotFit`). A fit rule that counts the KV cache at 32K is a spec v0.2 question.
- [x] **Step 6: Real run (maintainer, Pi):** pinned `llama-<tag>-bin-ubuntu-arm64.tar.gz` (or a source build at the tag if the binary doesn't run on Raspberry Pi OS), then `isometron run --models qwen3-4b`. Expected: backend `CPU`, a result file, 32K may take a long time. **Done 2026-12-09** on a Pi 5 8 GB with the ubuntu-arm64 build as is (no source build): backend CPU, board named, no flags; depth 0 PP 19.2 / TG 4.6 tok/s (5 min), 8K PP 7.9 / TG 0.6 (35 min), 32K OOM-killed (see 6a). README has a Raspberry Pi section.
- [x] **Step 7: Checkpoint (maintainer). Step 8: Commit** (`Support Raspberry Pi`); release `v0.1.2` (same spec version, so a patch release). **Done as part of v0.1.0** (maintainer skipped rc.4; released 2026-12-10).
