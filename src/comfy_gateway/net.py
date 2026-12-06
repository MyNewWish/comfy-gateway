"""Outgoing HTTP to the internet (Hugging Face, GitHub, Manager DB, Registry, PyPI, URLs).

Every request names the gateway with a generic User-Agent (the package and its
version, nothing about the user or machine) and has a timeout.
"""

from __future__ import annotations

import urllib.request
from typing import Any

from comfy_gateway import __version__

USER_AGENT = f"comfy-gateway/{__version__}"
TIMEOUT = 60.0


def request(
    url: str, *, headers: dict[str, str] | None = None, method: str | None = None
) -> urllib.request.Request:
    """A request carrying the gateway's User-Agent (unless `headers` names another)."""
    return urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})}, method=method
    )


def open_url(
    target: str | urllib.request.Request,
    *,
    timeout: float = TIMEOUT,
    opener: urllib.request.OpenerDirector | None = None,
) -> Any:
    """`urlopen` (or `opener.open`) with the User-Agent and a timeout; raises what it raises."""
    req = request(target) if isinstance(target, str) else target
    if not req.has_header("User-agent"):
        req.add_header("User-Agent", USER_AGENT)
    if opener is not None:
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)
