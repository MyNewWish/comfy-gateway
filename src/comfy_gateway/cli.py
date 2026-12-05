"""The `cg` command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from comfy_gateway import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cg", description="comfy-gateway command-line tool")
    parser.add_argument("--version", action="version", version=f"cg {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
