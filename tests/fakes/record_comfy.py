"""Re-capture the fake ComfyUI's recorded responses from a real, running ComfyUI.

    uv run python tests/fakes/record_comfy.py http://127.0.0.1:8188

Keeps only the node classes already in `recorded/object_info.json` (pass `--all`
to keep every class) and empties loader options, which the fake fills from the
model files in its own folder.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

RECORDED = Path(__file__).parent / "recorded"


def fetch(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="base URL of a running ComfyUI")
    parser.add_argument("--all", action="store_true", help="record every node class")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    models_file = RECORDED / "models.json"
    models = json.loads(models_file.read_text())
    info = fetch(f"{base}/object_info")
    if not args.all:
        keep = json.loads((RECORDED / "object_info.json").read_text()).keys()
        info = {cls: info[cls] for cls in keep if cls in info}
    for key in models["loader_fields"]:
        cls, _, name = key.partition(".")
        spec = info.get(cls, {}).get("input", {}).get("required", {}).get(name)
        if spec is not None:
            spec[0] = []
    models["folders"] = fetch(f"{base}/models")

    (RECORDED / "object_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (RECORDED / "system_stats.json").write_text(
        json.dumps(fetch(f"{base}/system_stats"), indent=2) + "\n"
    )
    models_file.write_text(json.dumps(models, indent=2) + "\n")
    print(f"recorded {len(info)} node classes from {base}")


if __name__ == "__main__":
    main()
