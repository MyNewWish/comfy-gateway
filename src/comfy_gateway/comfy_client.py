"""ComfyClient: everything that talks to a ComfyUI server over HTTP.

Health: ComfyUI answers only once it has loaded, and a ComfyUI that is loading
models or rendering can hold its server for seconds. A refused connection comes
back at once, so a timeout means something is there: it is `busy`, never
`down`, and nothing should start a second ComfyUI over it.
"""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast
from urllib.parse import urlsplit

from comfy_gateway.config import is_local_url

HEALTH_TIMEOUT = 3.0


class State(str, Enum):
    UP = "up"
    BUSY = "busy"
    DOWN = "down"


@dataclass(frozen=True)
class Health:
    state: State
    system_stats: dict[str, Any] | None = None

    @property
    def version(self) -> str | None:
        stats: dict[str, Any] = self.system_stats or {}
        system = stats.get("system")
        if not isinstance(system, dict):
            return None
        version = cast("dict[str, Any]", system).get("comfyui_version")
        return str(version) if version else None


def health(url: str, timeout: float = HEALTH_TIMEOUT) -> Health:
    """Whether ComfyUI at `url` answers (up), holds the connection (busy) or is absent (down).

    Only a reply that reads as ComfyUI's own `/system_stats` counts as up.
    """
    if not _listening(url, timeout):
        return Health(State.DOWN)
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/system_stats", timeout=timeout) as reply:
            stats = json.loads(reply.read())
    except TimeoutError:
        return Health(State.BUSY)
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            return Health(State.BUSY)
        return Health(State.DOWN)
    except (OSError, ValueError):
        return Health(State.DOWN)
    if isinstance(stats, dict) and "system" in stats and "devices" in stats:
        return Health(State.UP, stats)  # pyright: ignore[reportUnknownArgumentType]
    return Health(State.DOWN)


_TCP_MAXRTMS = 14
"""Windows' limit on connect retries; it retries a refused SYN for about 2 s by default."""


def _listening(url: str, timeout: float) -> bool:
    """False when nothing listens at a local `url` on Windows, found out in half a second.

    A listening ComfyUI, even a stuck one, completes the handshake in the kernel, so a
    failed loopback connect means nothing is there. Elsewhere this is left to `health`.
    """
    parts = urlsplit(url)
    if sys.platform != "win32" or not is_local_url(url) or parts.hostname is None:
        return True
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        family, kind, proto, _, address = socket.getaddrinfo(
            parts.hostname, port, type=socket.SOCK_STREAM
        )[0]
        with socket.socket(family, kind, proto) as probe:
            probe.setsockopt(socket.IPPROTO_TCP, _TCP_MAXRTMS, 500)
            probe.settimeout(timeout)
            probe.connect(address)
    except OSError:
        return False
    return True


def scan_ports(ports: tuple[int, ...], timeout: float = HEALTH_TIMEOUT) -> dict[str, Health]:
    """The health of ComfyUI on each of this machine's `ports`, probed together, in port order."""
    urls = [f"http://127.0.0.1:{port}" for port in ports]
    if not urls:
        return {}

    def probe(url: str) -> Health:
        return health(url, timeout)

    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        return dict(zip(urls, pool.map(probe, urls), strict=True))


class ComfyUnavailable(Exception):
    """ComfyUI did not answer (down, unreachable or not configured)."""


class ComfyClient:
    def __init__(self, url: str, *, timeout: float = 30.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def object_info(self) -> dict[str, Any]:
        """Every node class ComfyUI knows, with its input definitions."""
        data = self._get_json("/object_info")
        if not isinstance(data, dict):
            raise ComfyUnavailable(f"{self.url}/object_info did not return an object")
        return cast(dict[str, Any], data)

    def _get_json(self, path: str) -> Any:
        try:
            with urllib.request.urlopen(f"{self.url}{path}", timeout=self.timeout) as response:
                return json.loads(response.read())
        except (OSError, urllib.error.URLError, ValueError) as error:
            raise ComfyUnavailable(f"ComfyUI at {self.url} did not answer: {error}") from error
