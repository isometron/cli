# Isometron CLI

Comparable, version-pinned benchmarks for local LLMs.

> **Status: prototype.** Release candidates are available; expect rough edges. It implements [spec v0.1](https://github.com/isometron/methodology/blob/main/spec-v0.1.md).

## What it does

Isometron measures how fast LLMs run on your own hardware, in a way that can be compared fairly across machines:

- **Wraps existing runtimes** (llama.cpp first) instead of reinventing them.
- **Measures at realistic context depths** (0, 8K, 32K tokens), not just on an empty prompt.
- **Records everything that changes speed:** runtime build, backend, driver, flash attention, KV-cache type, batch sizes, offloaded layers.
- **Warns loudly** about CPU fallback and unstable runs.
- **Writes an open JSON result file** with the raw runtime log.

It ships as a single binary for macOS (Apple Silicon) and Linux (x86-64 and ARM64), with nothing else to install.

## Install

Download the archive for your machine from the [releases page](https://github.com/isometron/cli/releases), then:

```sh
# macOS (Apple Silicon); for Linux use linux_amd64 or linux_arm64
VERSION=0.1.0-rc.1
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

You need llama.cpp's `llama-bench`, build b13041 ([releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13041)). Then:

```sh
./isometron run --llama-bench /path/to/llama-bench
```

It picks the standard models that fit your machine, downloads them (checked by SHA-256), runs each at depths 0, 8K and 32K, and writes one JSON result file per model to `isometron-results/`. `./isometron run -h` lists the options.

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
