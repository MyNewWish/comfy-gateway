"""Verdicts and where Trust reports are kept."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from comfy_gateway.config import Config
from comfy_gateway.jsonfile import write_json

VERDICTS = ("low", "review", "high")
"""Worst last. A verdict informs an Approval; no verdict ever grants one."""


def worst(severities: Iterable[str]) -> str:
    """The verdict for a set of severities: the worst of them, `low` when there are none."""
    rank = max((VERDICTS.index(s) for s in severities), default=0)
    return VERDICTS[rank]


def report_path(config: Config, kind: str, subject: str, pin: str) -> Path:
    """`<Data>/reports/<kind>/<subject>@<pin>.json` (`kind` is nodes or models)."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", subject)
    return config.reports_dir / kind / f"{safe}@{pin}.json"


def save_report(path: Path, report: dict[str, Any]) -> None:
    write_json(path, report)


def load_report(path: Path) -> dict[str, Any] | None:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]
