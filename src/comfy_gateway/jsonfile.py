"""The one way the gateway writes the JSON files people read: Manifests, Mappings,
job.json, Test run results, Trust reports, caches.

Two-space indent, UTF-8 (non-ASCII kept as is), a trailing newline.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


def dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def write_json(path: Path, data: Any, *, atomic: bool = False) -> None:
    """Write `data` to `path` (creating its folder).

    `atomic` writes a temporary file next to it and renames it over `path`, so a
    reader never sees half a file (for files several threads or processes update).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps(data)
    if not atomic:
        path.write_text(text, encoding="utf-8")
        return
    partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)
