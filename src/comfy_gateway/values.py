"""Narrowing JSON values (Manifests, Catalogs, API replies) to the types code expects."""

from __future__ import annotations

from typing import Any


def as_str(value: Any) -> str | None:
    """A non-empty string, else None."""
    return value if isinstance(value, str) and value else None


def as_int(value: Any) -> int | None:
    """An integer (not a bool), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None
