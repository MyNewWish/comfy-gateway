"""Which Node pack provides a node class: ComfyUI-Manager's node database.

`{CG_MANAGER_DB_URL}/extension-node-map.json` maps each pack's repo URL to
`[[class, ...], {"title_aux": ..., "nodename_pattern"?: <regex>}]`. Several
packs may claim a class; the pack covering the most of the missing classes wins,
ties going to the one listed first. Only GitHub packs can be installed (from a
zip pinned to a commit), so other entries are ignored.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, cast

from comfy_gateway.trust import pack_key

TIMEOUT = 60.0


class NodeDbError(Exception):
    """ComfyUI-Manager's node database could not be read."""


@dataclass(frozen=True)
class PackMatch:
    repo: str
    """The pack's GitHub URL as the database lists it."""
    classes: tuple[str, ...]
    """The missing classes it provides, sorted."""


@dataclass(frozen=True)
class _Listed:
    repo: str
    classes: frozenset[str]
    pattern: re.Pattern[str] | None

    def provides(self, cls: str) -> bool:
        return cls in self.classes or bool(self.pattern and self.pattern.search(cls))


def load_node_map(manager_db_url: str) -> list[_Listed]:
    url = f"{manager_db_url}/extension-node-map.json"
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as reply:
            data: Any = json.loads(reply.read())
    except (OSError, ValueError) as error:
        raise NodeDbError(f"cannot read {url}: {error}") from error
    if not isinstance(data, dict):
        raise NodeDbError(f"{url} is not a JSON object")
    listed: list[_Listed] = []
    for repo, value in cast(dict[str, Any], data).items():
        if pack_key(repo) is None or not isinstance(value, list) or not value:
            continue
        entry = cast(list[Any], value)
        names: Any = entry[0]
        meta: Any = entry[1] if len(entry) > 1 else {}
        classes = frozenset(
            str(n) for n in cast(list[Any], names if isinstance(names, list) else [])
        )
        pattern = None
        raw = cast(dict[str, Any], meta).get("nodename_pattern") if isinstance(meta, dict) else None
        if isinstance(raw, str) and raw:
            try:
                pattern = re.compile(raw)
            except re.error:
                pattern = None
        listed.append(_Listed(repo, classes, pattern))
    return listed


def match_packs(classes: list[str], listed: list[_Listed]) -> tuple[list[PackMatch], list[str]]:
    """The packs that provide `classes`, and the classes no listed pack provides."""
    remaining = set(classes)
    unknown = sorted(c for c in remaining if not any(p.provides(c) for p in listed))
    remaining -= set(unknown)
    matches: list[PackMatch] = []
    while remaining:
        best = max(listed, key=lambda p: sum(p.provides(c) for c in remaining))
        covered = sorted(c for c in remaining if best.provides(c))
        matches.append(PackMatch(best.repo, tuple(covered)))
        remaining -= set(covered)
    return matches, unknown
