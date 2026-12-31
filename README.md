# Isometron CLI

Comparable, version-pinned benchmarks for local LLMs.

> **Status: early.** v0.4.1 is the current release; expect rough edges. It implements [spec v0.2](https://github.com/isometron/methodology/blob/main/spec-v0.2.md) (final, 30 December 2026). v0.3.1 and earlier implement [spec v0.1](https://github.com/isometron/methodology/blob/main/spec-v0.1.md).

## What it does

Isometron measures how fast LLMs run on your own hardware, in a way that can be compared fairly across machines:

- **Wraps existing runtimes** (llama.cpp first) instead of reinventing them.
- **Measures at realistic context depths** (0, 8K, 32K tokens), not just on an empty prompt.
- **Measures sustained speed:** 10 minutes of writing, to show whether the machine slows as it heats.
- **Records everything that changes speed:** runtime build, backend, driver, flash attention, KV-cache type, batch sizes, offloaded layers.
- **Warns loudly** about CPU fallback and unstable runs.
- **Writes an open JSON result file** with the raw runtime log.

It ships as a single binary for macOS (Apple Silicon) and Linux (x86-64 and ARM64), with nothing else to install.

## Install

Download the archive for your machine from the [releases page](https://github.com/isometron/cli/releases), then:

```sh
# macOS (Apple Silicon); for Linux use linux_amd64 or linux_arm64
VERSION=0.4.1
curl -LO https://github.com/isometron/cli/releases/download/v$VERSION/isometron_${VERSION}_darwin_arm64.tar.gz
curl -LO https://github.com/isometron/cli/releases/download/v$VERSION/checksums.txt
shasum -a 256 --ignore-missing -c checksums.txt
tar xzf isometron_${VERSION}_darwin_arm64.tar.gz
./isometron version
```

The macOS binary is not signed by Apple yet. Downloads made with `curl` run as is. If you downloaded the archive in a browser, macOS blocks the binary; allow it with:

```sh
xattr -d com.apple.quarantine isometron
```

## Run the benchmark

You need llama.cpp's `llama-bench` from llama.cpp v1.2.0, build b13368 ([releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)). Then:

```sh
./isometron run --llama-bench /path/to/llama-bench
```

It picks the standard models that fit your machine (and names the ones it leaves out for memory), downloads them (checked by SHA-256), runs the sustained test, then runs each model at depths 0, 8K and 32K, and writes one JSON result file per model, plus one for the sustained test, to `isometron-results/`. `./isometron run -h` lists the options. If you're signed in (see "Sign in"), it offers to submit the new results when it's done (default no); `--submit` submits them without asking, for scripts.

Before it starts, it checks for other model servers (llama-server, Ollama, LM Studio, vLLM). A running server holds memory and competes for memory bandwidth, so the CLI warns and asks whether to continue; scripts and `--yes` continue, and the warning is repeated at the end of the run. For Ollama and LM Studio it first asks the app's local API whether a model is loaded: an app that's open with no model loaded is only mentioned in one line, and the run goes on.

### What spec v0.2 changes

- **7 repeats** per measurement instead of 5. The first 2 are warm-up: they're kept in the result file but left out of the median and standard deviation.
- **A 60-second pause before each depth** of each model, so every measurement starts from the same rested state (a fanless laptop runs noticeably slower straight after load).
- **A 10-minute sustained test** first, with qwen3-4b: it reports the speed in the last minute and how much it dropped from the first minute, and prints a progress line about once a minute. Skip it with `--no-sustained`.
- **"did not fit (predicted)":** a depth whose published memory need (plus 10%) is more than your machine's usable memory isn't attempted; the result records both figures. Before, a Raspberry Pi spent about two hours at 32K before the system stopped the run.
- **Threads are capped** at the CPUs the process may use, when that is fewer than llama.cpp's default (the host's physical cores), as in a container with a small CPU quota (common on rented GPUs); the run prints a `Threads:` line when it does. Other machines keep llama.cpp's default.
  In a container, the limit is the smallest CPU quota along the process's cgroup path (cgroup v2 or v1), so a quota set on a parent cgroup counts too.
- A measurement that **slowed during measurement** (the machine slowed as it heated) is noted under the summary; it's still compared.

**How long it takes**, measured with llama.cpp v1.2.0: each model took about 4–5 minutes on an A100 and on an RTX 5060 Ti, including its three 60-second pauses. On an M4 MacBook Air (fanless), qwen3-4b took about 26 minutes, 20 of them at 32K, and qwen3.5-9b about 14 minutes. Add 11 minutes for the sustained test and its pause.

To use model files you already have, pass `--models-dir FOLDER` (or set `ISOMETRON_MODELS_DIR`). Each file is checked by SHA-256 before use (once; the result is remembered), a file that doesn't match is never used, and a folder that doesn't exist stops the run.

## Sign in

Sign in to the Isometron platform with your GitHub account, so results you submit are credited to you:

```sh
./isometron login           # prints a code; approve it at github.com/login/device
./isometron whoami          # who you're signed in as
./isometron logout          # revokes this sign-in on the platform and forgets it
```

`login` works over SSH too: it only prints a code and a link, which you can open on any device. The sign-in is kept in `~/.config/isometron/credentials.json`, or `$XDG_CONFIG_HOME/isometron/credentials.json` when `XDG_CONFIG_HOME` is set (readable only by you), one per platform address, and never printed. It stops working after 90 days unused; run `isometron login` again. Each sign-in shows on the platform's Tokens page as "isometron CLI on <os>/<arch>" (or `--name`), where you can revoke it. If the platform can't be reached, `logout` keeps the sign-in and says so; `logout --forget` removes it here without asking the platform.

The platform address is `--url`, else `ISOMETRON_API_URL`, else `http://localhost:8000`. Sign-in details are only sent over `https://`, or over `http://` to this machine itself.

## Submit results

`isometron submit` sends result files to the Isometron platform, as you once you've signed in.

```sh
./isometron submit isometron-results          # every .json file in the folder
./isometron submit isometron-results/20261218-231048_qwen3-4b.json
```

Each file is published at once, waits for the maintainer's review (for example, new hardware), is reported as already on the platform, or is rejected with the reasons. Files are checked before sending (at most 5 MB, valid JSON), and sending a file twice is safe. For scripts and CI, `ISOMETRON_TOKEN` can hold a token instead of signing in; the platform's admin key (`ISOMETRON_ADMIN_KEY`) still works until platform v1.0.

## Run on a rented NVIDIA GPU

`scripts/rented-gpu.sh` sets up and runs everything on a rented Linux x86-64 GPU machine (RunPod, Vast.ai, or similar) whose NVIDIA driver supports CUDA 12.8 or newer. On the machine:

```sh
curl -fsSLO https://raw.githubusercontent.com/isometron/cli/v0.4.1/scripts/rented-gpu.sh
chmod +x rented-gpu.sh
tmux new -s bench          # so a dropped SSH connection doesn't stop the run
./rented-gpu.sh            # or: ./rented-gpu.sh --models qwen3-4b
```

It downloads llama.cpp's pinned CUDA build and the isometron release (checked against `checksums.txt`), saves a record of the host (GPU, driver, PCIe link, power limits, CPU, memory, and the container's CPU and memory limits) next to the results, runs the benchmark, and prints the `scp` command to copy the results home. Running it again skips what is already done. When you're finished, terminate the machine: stopped machines still bill for disk.

## Run on a Raspberry Pi

Tested on a Raspberry Pi 5 (8 GB) with 64-bit Raspberry Pi OS (Debian 13). A 32-bit OS won't work. llama.cpp's Ubuntu arm64 build runs as is on Raspberry Pi OS, so there's nothing to compile:

```sh
VERSION=0.4.1
curl -LO https://github.com/isometron/cli/releases/download/v$VERSION/isometron_${VERSION}_linux_arm64.tar.gz
curl -LO https://github.com/isometron/cli/releases/download/v$VERSION/checksums.txt
sha256sum --ignore-missing -c checksums.txt
tar xzf isometron_${VERSION}_linux_arm64.tar.gz

curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-arm64.tar.gz
tar xzf llama-b13368-bin-ubuntu-arm64.tar.gz

# nohup keeps it running if your SSH connection drops; follow along with: tail -f run.log
LD_LIBRARY_PATH=$PWD/llama-b13368 nohup ./isometron run --yes \
  --llama-bench $PWD/llama-b13368/llama-bench --models qwen3-4b > run.log 2>&1 &
```

It runs on the CPU, so it's slow. Under spec v0.1 (5 repeats), qwen3-4b took about 5 minutes at depth 0 and 35 minutes at 8K on a Pi 5; v0.2's 7 repeats make that roughly 7 and 50 minutes (estimated, not yet measured), plus the sustained test and the pauses. At 32K the model needs more memory than an 8 GB Pi can give it, so the CLI records that depth as "did not fit (predicted)" without attempting it.

## Build from source

Requires Go 1.26 or newer.

```sh
git clone https://github.com/isometron/cli.git
cd cli
go build -o isometron .
./isometron version
```

## Update check

Before a run, a release build asks GitHub whether a newer version exists. It makes two anonymous requests, `GET https://api.github.com/repos/isometron/cli/releases/latest` and that release's `metadata.json`, and sends nothing about you or your machine. It checks at most once a day (cached in `~/.cache/isometron/update.json`), gives up after 2 seconds, and never stops a run because it failed.

If a newer version exists, you're asked whether to continue; scripts (no terminal, or `--yes`) continue automatically.

Turn it off with `--no-update-check` or `ISOMETRON_NO_UPDATE_CHECK=1`.

## License

[Apache-2.0](LICENSE)
