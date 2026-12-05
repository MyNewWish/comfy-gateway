"""A fake `nvidia-smi`, run through a wrapper script placed first on PATH.

Usage (by the wrapper): `python nvidia_smi.py <state.json> [nvidia-smi args...]`.

`state.json` holds `{"gpus": [{...}], "exit_code": 0, "error": ""}` with each GPU's
fields named as `nvidia-smi --query-gpu` names them (`name`, `memory.total` in MiB,
`driver_version`, `compute_cap`, ...). Supports `--query-gpu=<fields>` with
`--format=csv[,noheader][,nounits]`, and a bare call that prints a short table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

UNITS = {"memory.total": "MiB", "memory.used": "MiB", "memory.free": "MiB"}


def main(argv: list[str]) -> int:
    state = json.loads(Path(argv[0]).read_text())
    args = argv[1:]
    if state.get("exit_code"):
        print(state.get("error") or "NVIDIA-SMI has failed.", file=sys.stderr)
        return int(state["exit_code"])
    gpus: list[dict[str, object]] = state.get("gpus", [])
    query = next((a.split("=", 1)[1] for a in args if a.startswith("--query-gpu=")), None)
    fmt = next((a.split("=", 1)[1] for a in args if a.startswith("--format=")), "csv")
    if query is None:
        for index, gpu in enumerate(gpus):
            print(f"GPU {index}: {gpu.get('name')} ({gpu.get('memory.total')}MiB)")
        return 0
    fields = [f.strip() for f in query.split(",")]
    options = set(fmt.split(","))
    if "noheader" not in options:
        print(
            ", ".join(
                f + (f" [{UNITS[f]}]" if f in UNITS and "nounits" not in options else "")
                for f in fields
            )
        )
    for index, gpu in enumerate(gpus):
        values = []
        for f in fields:
            value = index if f == "index" else gpu.get(f, "[N/A]")
            if f in UNITS and "nounits" not in options:
                value = f"{value} {UNITS[f]}"
            values.append(str(value))
        print(", ".join(values))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
