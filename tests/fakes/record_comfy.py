"""Re-capture the fake ComfyUI's recorded responses from a real, running ComfyUI.

    uv run python tests/fakes/record_comfy.py http://127.0.0.1:8188
    uv run python tests/fakes/record_comfy.py http://127.0.0.1:8188 --add CLASS [CLASS ...]

Without `--add`, re-records every node class already in `recorded/object_info.json`
(pass `--all` to keep every class), `system_stats.json` and the model folders.

With `--add`, records only the named classes, appended after the existing ones
(or replacing a named class already recorded), and leaves every other class,
`system_stats.json` and `models.json` as they are: use it to add the classes a
new Workflow needs.

Either way loader options (`models.json` `loader_fields`) are emptied: the fake
fills them from the model files in its own folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

RECORDED = Path(__file__).parent / "recorded"
NL = "\n"


def fetch(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="base URL of a running ComfyUI")
    parser.add_argument("--all", action="store_true", help="record every node class")
    parser.add_argument(
        "--add", nargs="+", metavar="CLASS", help="record only these classes, keep the rest"
    )
    parser.add_argument("--recorded", type=Path, default=RECORDED, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    recorded: Path = args.recorded

    models_file = recorded / "models.json"
    models = json.loads(models_file.read_text(encoding="utf-8"))
    info_file = recorded / "object_info.json"
    live = fetch(f"{base}/object_info")
    if args.add:
        missing = [cls for cls in args.add if cls not in live]
        if missing:
            sys.exit(f"{base} does not know: {', '.join(missing)}")
        added = {cls: live[cls] for cls in args.add}
        empty_loader_options(added, models["loader_fields"])
        text = splice(info_file.read_text(encoding="utf-8"), added)
        info_file.write_text(text, encoding="utf-8", newline=NL)
        print(f"added {len(args.add)} node classes from {base}: {', '.join(args.add)}")
        return

    info = live
    if not args.all:
        keep = json.loads(info_file.read_text(encoding="utf-8")).keys()
        info = {cls: info[cls] for cls in keep if cls in info}
    empty_loader_options(info, models["loader_fields"])
    models["folders"] = fetch(f"{base}/models")

    write(info_file, info)
    write(recorded / "system_stats.json", fetch(f"{base}/system_stats"))
    write(models_file, models)
    print(f"recorded {len(info)} node classes from {base}")


def splice(text: str, classes: dict[str, Any]) -> str:
    """`text` (a non-empty JSON object of node classes) with `classes` replaced or appended.

    Every other class keeps its text as it is, hand-compacted layout included.
    """
    decoder = json.JSONDecoder()
    spans: dict[str, tuple[int, int]] = {}
    at = text.index("{") + 1
    while True:
        at = _skip(text, at, ",")
        if text[at] == "}":
            break
        key, at = decoder.raw_decode(text, at)
        at = _skip(text, at, ":")
        _, stop = decoder.raw_decode(text, at)
        spans[key] = (at, stop)
        at = stop
    out, last = "", 0
    for key, (start, stop) in sorted(spans.items(), key=lambda item: item[1]):
        if key in classes:
            out += text[last:start] + _dump(classes[key])
            last = stop
    out += text[last : max(stop for _, stop in spans.values())]
    for key, value in classes.items():
        if key not in spans:
            out += f',{NL}  "{key}": {_dump(value)}'
    return out + NL + "}" + NL


def _skip(text: str, at: int, separators: str) -> int:
    while text[at].isspace() or text[at] in separators:
        at += 1
    return at


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False).replace(NL, NL + "  ")


def empty_loader_options(info: dict[str, Any], loader_fields: dict[str, str]) -> None:
    for key in loader_fields:
        cls, _, name = key.partition(".")
        inputs = info.get(cls, {}).get("input", {})
        spec = inputs.get("required", {}).get(name) or inputs.get("optional", {}).get(name)
        if spec is not None:
            spec[0] = []


if __name__ == "__main__":
    main()
