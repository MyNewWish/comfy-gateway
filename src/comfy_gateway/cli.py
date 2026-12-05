"""The `cg` command-line entry point.

Every command follows the output contract in `comfy_gateway.output`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from comfy_gateway import __version__
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.project import init_project


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json", action="store_true", help="print a final JSON summary line after the items"
    )

    parser = argparse.ArgumentParser(prog="cg", description="comfy-gateway command-line tool")
    parser.add_argument("--version", action="version", version=f"cg {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    init = commands.add_parser(
        "init",
        parents=[common],
        help="create a Project folder",
        description="Create a Project folder.",
    )
    init.add_argument("dir", type=Path, help="the Project folder to create")
    init.add_argument(
        "--data-dir",
        type=Path,
        help="the Data folder (default: <dir>/data, gitignored)",
    )
    init.add_argument(
        "--vendor",
        action="store_true",
        help="copy the gateway source into the Project folder instead of pinning a commit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return ExitCode.OK

    reporter = Reporter(args.command, json_summary=args.json)
    if args.command == "init":
        code = init_project(args.dir, data_dir=args.data_dir, vendor=args.vendor, reporter=reporter)
        return reporter.finish(code)
    parser.error(f"unknown command {args.command}")
