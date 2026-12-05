"""A fake `git`, run through a wrapper script placed first on PATH.

Usage (by the wrapper): `python git.py <state.json> [git args...]`.

`state.json` holds `{"head": "<sha>" | null, "dirty": bool, "remote_branches": [...]}`.
Answers the questions the gateway asks of its own checkout: `rev-parse HEAD`,
`status --porcelain` and `branch -r --contains <commit>`, with an optional
leading `-C <dir>`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    state = json.loads(Path(argv[0]).read_text())
    args = argv[1:]
    if args[:1] == ["-C"]:
        args = args[2:]
    head = state.get("head")
    if head is None:
        print(
            "fatal: not a git repository (or any of the parent directories): .git", file=sys.stderr
        )
        return 128
    if args[:2] == ["rev-parse", "HEAD"]:
        print(head)
        return 0
    if args[:1] == ["status"] and "--porcelain" in args:
        if state.get("dirty"):
            print(" M src/comfy_gateway/cli.py")
        return 0
    if args[:3] == ["branch", "-r", "--contains"]:
        for branch in state.get("remote_branches", []):
            print(f"  {branch}")
        return 0
    print(f"fake git: unsupported arguments {args}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
