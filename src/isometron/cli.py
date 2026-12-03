"""Command-line entry point.

The core of this CLI uses only the Python standard library, so it installs
cleanly anywhere Python 3.9+ is available.
"""

import argparse
import sys
from typing import Optional, Sequence

from isometron import __version__

STATUS = (
    "Isometron {version} is an early development release.\n"
    "Benchmarking is not available yet.\n"
    "\n"
    "Follow progress: https://github.com/isometron/cli\n"
    "Updates:         https://isometron.dev\n"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isometron",
        description="Comparable, version-pinned benchmarks for local LLMs.",
    )
    parser.add_argument(
        "--version", action="version", version=f"isometron {__version__}"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    build_parser().parse_args(argv)
    sys.stdout.write(STATUS.format(version=__version__))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
