"""The Catalog: known models with pinned download URLs, sizes and SHA-256.

Two layers, the first match wins: the Project folder's own `catalog.json`
(the user's additions, same shape) and the bundled `catalog.json` (seeded from
IV Studio's model list). Hugging Face URLs follow `HF_ENDPOINT`.

An entry covers a file a workflow names when the name (or its last path part)
is the entry's `filename` or one of its `alt` names, or matches one of its
`accept` patterns (case-insensitive regular expressions on the file name).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from comfy_gateway.config import DEFAULT_HF_ENDPOINT, Config
from comfy_gateway.values import as_str

BUNDLED = Path(__file__).with_name("catalog.json")
PROJECT_CATALOG = "catalog.json"


class CatalogError(ValueError):
    """A catalog.json cannot be read."""


def basename(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


@dataclass(frozen=True)
class CatalogEntry:
    filename: str
    dest: str | None = None
    url: str | None = None
    sha256: str | None = None
    size: int | None = None
    alt: tuple[str, ...] = ()
    accept: tuple[str, ...] = ()
    gated: str | None = None
    """The licence page to accept before Hugging Face serves the file."""

    @property
    def names(self) -> tuple[str, ...]:
        return (basename(self.filename), *(basename(a) for a in self.alt))

    def covers(self, name: str) -> bool:
        """Whether a file called `name` is this model (or another version of it)."""
        return basename(name) in self.names or self.accepts(name)

    def accepts(self, name: str) -> bool:
        base = basename(name)
        return any(re.search(p, base, re.IGNORECASE) for p in self.accept)


@dataclass(frozen=True)
class Catalog:
    entries: tuple[CatalogEntry, ...]

    @classmethod
    def load(cls, config: Config) -> Catalog:
        entries: list[CatalogEntry] = []
        for path in (config.project_dir / PROJECT_CATALOG, BUNDLED):
            if path.is_file():
                entries += _read(path, config.hf_endpoint)
        return cls(tuple(entries))

    @classmethod
    def bundled(cls) -> Catalog:
        """The bundled Catalog alone, for when there is no Project."""
        return cls(tuple(_read(BUNDLED, DEFAULT_HF_ENDPOINT)))

    def find(self, filename: str) -> CatalogEntry | None:
        """The entry for `filename`: by name or alternative name first, then by pattern."""
        base = basename(filename)
        for entry in self.entries:
            if base in entry.names:
                return entry
        for entry in self.entries:
            if entry.accepts(filename):
                return entry
        return None


def _read(path: Path, hf_endpoint: str) -> list[CatalogEntry]:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CatalogError(f"{path} is not valid JSON: {error}") from error
    models: Any = cast(dict[str, Any], data).get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise CatalogError(f"{path} has no `models` list")
    entries: list[CatalogEntry] = []
    for raw in cast(list[Any], models):
        if not isinstance(raw, dict):
            continue
        m = cast(dict[str, Any], raw)
        filename = m.get("filename")
        if not isinstance(filename, str) or not filename:
            continue
        url = as_str(m.get("url"))
        if url and url.startswith(DEFAULT_HF_ENDPOINT + "/"):
            url = hf_endpoint + url[len(DEFAULT_HF_ENDPOINT) :]
        size = m.get("size")
        sha256 = as_str(m.get("sha256"))
        entries.append(
            CatalogEntry(
                filename=filename,
                dest=as_str(m.get("dest")),
                url=url,
                sha256=sha256.lower() if sha256 else None,
                size=size if isinstance(size, int) else None,
                alt=_strs(m.get("alt")),
                accept=_strs(m.get("accept")),
                gated=as_str(m.get("gated")),
            )
        )
    return entries


def _strs(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(v for v in cast(list[Any], value) if isinstance(v, str) and v)
