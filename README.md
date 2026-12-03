# Isometron CLI

Comparable, version-pinned benchmarks for local LLMs.

> **Status: early development.** This release reserves the package and sets up publishing. Benchmarking is not available yet.

## What it will do

Isometron measures how fast LLMs run on your own hardware, in a way that can be compared fairly across machines:

- **Wraps existing runtimes** (llama.cpp and MLX first; Ollama and vLLM later) instead of reinventing them.
- **Measures at realistic context depths** (0, 8K, 32K tokens), not just on an empty prompt.
- **Records everything that changes speed:** runtime build, backend, driver, flash attention, KV-cache type, batch sizes, offloaded layers, temperatures.
- **Warns loudly** about CPU fallback, partial offload, and thermal throttling.
- **Writes an open JSON result file** with the raw runtime log, and submits it to [isometron.dev](https://isometron.dev) only if you choose to.

The CLI core uses only the Python standard library.

## Install

```sh
uv tool install isometron
# or
pipx install isometron
```

```sh
isometron --version
```

## License

[Apache-2.0](LICENSE)
