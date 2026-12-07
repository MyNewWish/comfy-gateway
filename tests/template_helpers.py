"""Helpers for the Predefined Template tests (`test_templates.py`, `test_template_<name>.py`)."""

import json
import re
from pathlib import Path
from typing import Any

from curated import CURATED
from fakes.plugin import FakeComfy


def lines(out: str, code: str) -> list[str]:
    """The item lines with this code."""
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def fields(line: str) -> dict[str, str]:
    """The `key=value` fields of an item line, JSON-quoted values unquoted."""
    pairs = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)', line)
    return {key: json.loads(value) if value.startswith('"') else value for key, value in pairs}


def install_models(fake_comfy: FakeComfy, template: str) -> None:
    """Put the Template's models in the fake ComfyUI's models folder."""
    for folder, filename in CURATED[template].models:
        fake_comfy.add_model(folder, filename)


def mapping_of(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "mapping.json").read_text("utf-8"))


def bound(prompt: dict[str, Any], mapping: dict[str, Any], param: str) -> list[Any]:
    """The values the prompt holds at each of the Param's Binds."""
    values: list[Any] = []
    for bind in mapping["params"][param]["binds"]:
        node, field = bind["to"].split(".", 1)
        values.append(prompt[node]["inputs"][field])
    return values


def submitted(fake_comfy: FakeComfy) -> list[dict[str, Any]]:
    """The prompts the fake ComfyUI received, in order."""
    return [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]
