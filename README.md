# Isometron CLI

Comparable, version-pinned benchmarks for local LLMs.

> **Status: early development.** The CLI is being built; benchmarking is not available yet. It implements [spec v0.1](https://github.com/isometron/methodology/blob/main/spec-v0.1.md).

## What it will do

Isometron measures how fast LLMs run on your own hardware, in a way that can be compared fairly across machines:

- **Wraps existing runtimes** (llama.cpp first) instead of reinventing them.
- **Measures at realistic context depths** (0, 8K, 32K tokens), not just on an empty prompt.
- **Records everything that changes speed:** runtime build, backend, driver, flash attention, KV-cache type, batch sizes, offloaded layers.
- **Warns loudly** about CPU fallback and unstable runs.
- **Writes an open JSON result file** with the raw runtime log.

It ships as a single binary for macOS (Apple Silicon) and Linux (x86-64 and ARM64), with nothing else to install.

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
