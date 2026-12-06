"""A fake ComfyUI Python for tests: records `python -m pip install ...` instead of installing.

Run as ``python comfy_python.py <state.json> <args...>``. Each install call appends
``{"argv": [...], "requirements": {<-r file>: <its text>}, "constraints": {<-c file>:
<its text>}}`` to the state's `calls` list; the state's `exit_code` (default 0) is
returned, with `stderr` printed. ``-m pip list --format=json`` prints the state's
`installed` packages (``{name: version}``) and is not recorded.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    state_file = Path(argv[0])
    args = argv[1:]
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if args[:3] == ["-m", "pip", "list"]:
        installed = state.get("installed", {})
        print(json.dumps([{"name": n, "version": v} for n, v in installed.items()]))
        return 0
    requirements: dict[str, str] = {}
    constraints: dict[str, str] = {}
    for flag, value in itertools.pairwise(args):
        if flag in ("-r", "--requirement"):
            requirements[value] = Path(value).read_text(encoding="utf-8")
        if flag in ("-c", "--constraint"):
            constraints[value] = Path(value).read_text(encoding="utf-8")
    state.setdefault("calls", []).append(
        {"argv": args, "requirements": requirements, "constraints": constraints}
    )
    state_file.write_text(json.dumps(state))
    code = int(state.get("exit_code", 0))
    if code:
        print(state.get("stderr", "ERROR: pip failed"), file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
