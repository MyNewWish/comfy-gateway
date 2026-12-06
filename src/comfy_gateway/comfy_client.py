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
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast
from urllib.parse import urlsplit

from comfy_gateway.config import is_local_url

HEALTH_TIMEOUT = 3.0
MANAGER_REBOOT_PATHS = ("/api/manager/reboot", "/manager/reboot", "/v2/manager/reboot")
"""ComfyUI-Manager's reboot route, newest first (older Managers have no `/api` prefix)."""
MANAGER_VERSION_PATHS = ("/api/manager/version", "/manager/version", "/v2/manager/version")
"""ComfyUI-Manager's version route: asking it changes nothing."""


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


class ComfyRejected(Exception):
    """ComfyUI answered but refused the request (for example an invalid prompt)."""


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

    def folder_paths(self) -> dict[str, list[str]] | None:
        """Each model folder's directories on ComfyUI's machine, `extra_model_paths` included.

        From ComfyUI's `/internal/folder_paths`; None when this ComfyUI does not offer it.
        """
        try:
            data = self._request("GET", "/internal/folder_paths")
        except ComfyRejected:
            return None
        if not isinstance(data, dict):
            return None
        paths: dict[str, list[str]] = {}
        for name, value in cast(dict[str, Any], data).items():
            if isinstance(value, list):
                paths[name] = [str(p) for p in cast(list[Any], value) if isinstance(p, str)]
        return paths

    # Jobs: upload, submit, history, view, queue and cancel.

    def upload(
        self, data: bytes, filename: str, *, subfolder: str = "", overwrite: bool = False
    ) -> str:
        """Upload a file into ComfyUI's input folder; returns the `subfolder/name` to use.

        With `overwrite=False` ComfyUI keeps an identical file under its name and picks
        another name for different content, so the returned name may differ.
        """
        boundary = uuid.uuid4().hex
        fields = {"type": "input", "subfolder": subfolder, "overwrite": str(overwrite).lower()}
        body = b"".join(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
            ).encode()
            for key, value in fields.items()
        )
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        body += data + f"\r\n--{boundary}--\r\n".encode()
        answer = self._request(
            "POST",
            "/upload/image",
            body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        reply = cast(dict[str, Any], answer) if isinstance(answer, dict) else {}
        if not isinstance(reply.get("name"), str):
            raise ComfyRejected(f"upload of {filename} returned {answer!r}")
        name: str = reply["name"]
        folder = reply.get("subfolder") or ""
        return f"{folder}/{name}" if isinstance(folder, str) and folder else name

    def submit(self, graph: dict[str, Any], *, client_id: str, prompt_id: str) -> str:
        """Queue an API-format workflow under `prompt_id`; raises ComfyRejected if invalid."""
        body = {"prompt": graph, "client_id": client_id, "prompt_id": prompt_id}
        answer = self._post_json("/prompt", body)
        if not isinstance(answer, dict):
            raise ComfyRejected(f"/prompt returned {answer!r}")
        reply = cast(dict[str, Any], answer)
        return str(reply.get("prompt_id") or prompt_id)

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        """The history entry of a finished prompt, or None while it is queued or running."""
        data = self._request("GET", f"/history/{urllib.parse.quote(prompt_id)}")
        entry: Any = cast(dict[str, Any], data).get(prompt_id) if isinstance(data, dict) else None
        return cast(dict[str, Any], entry) if isinstance(entry, dict) else None

    def view(self, filename: str, *, subfolder: str = "", kind: str = "output") -> bytes:
        """The bytes of an output, temp or input file."""
        query = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": kind})
        return self._get_bytes(f"/view?{query}")

    def queue(self) -> tuple[list[str], list[str]]:
        """Prompt ids (running, pending) in ComfyUI's queue."""
        data = self._request("GET", "/queue")
        if not isinstance(data, dict):
            return [], []
        queue = cast(dict[str, Any], data)

        def ids(key: str) -> list[str]:
            entries: Any = queue.get(key) or []
            return [
                str(cast(list[Any], e)[1])
                for e in cast(list[Any], entries)
                if isinstance(e, list) and len(cast(list[Any], e)) > 1
            ]

        return ids("queue_running"), ids("queue_pending")

    def delete_queued(self, prompt_ids: list[str]) -> None:
        """Remove these pending prompts from the queue (never `clear`)."""
        self._post_json("/queue", {"delete": prompt_ids})

    def interrupt(self, prompt_id: str) -> None:
        """Interrupt `prompt_id` if it is the one running; always names the prompt."""
        self._post_json("/interrupt", {"prompt_id": prompt_id})

    def manager_reboot(self) -> bool:
        """Ask ComfyUI-Manager to restart ComfyUI; False when no Manager answers.

        A reply that never comes (the process went away first) counts as sent.
        """
        for path in MANAGER_REBOOT_PATHS:
            try:
                self._request("GET", path)
            except ComfyRejected:
                continue
            except ComfyUnavailable:
                return True
            return True
        return False

    def has_manager(self) -> bool | None:
        """Whether ComfyUI-Manager is installed, asked without rebooting; None when unknown."""
        for path in MANAGER_VERSION_PATHS:
            try:
                self._get_bytes(path)
            except ComfyRejected:
                continue
            except ComfyUnavailable:
                return None
            return True
        return False

    def websocket_url(self, client_id: str) -> str:
        base = "ws" + self.url.removeprefix("http")
        return f"{base}/ws?clientId={urllib.parse.quote(client_id)}"

    def _get_json(self, path: str) -> Any:
        try:
            with urllib.request.urlopen(f"{self.url}{path}", timeout=self.timeout) as response:
                return json.loads(response.read())
        except (OSError, urllib.error.URLError, ValueError) as error:
            raise ComfyUnavailable(f"ComfyUI at {self.url} did not answer: {error}") from error

    def _post_json(self, path: str, body: Any) -> Any:
        data = json.dumps(body).encode()
        return self._request("POST", path, data, {"Content-Type": "application/json"})

    def _get_bytes(self, path: str) -> bytes:
        request = urllib.request.Request(f"{self.url}{path}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise ComfyRejected(f"{path} failed: HTTP {error.code}") from error
        except OSError as error:
            raise ComfyUnavailable(f"ComfyUI at {self.url} did not answer: {error}") from error

    def _request(
        self,
        method: str,
        path: str,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, headers=headers or {}, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = response.read()
        except urllib.error.HTTPError as error:
            raise ComfyRejected(_error_detail(path, error)) from error
        except OSError as error:
            raise ComfyUnavailable(f"ComfyUI at {self.url} did not answer: {error}") from error
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError as error:
            raise ComfyUnavailable(f"ComfyUI at {self.url}{path} sent invalid JSON") from error


def _error_detail(path: str, error: urllib.error.HTTPError) -> str:
    try:
        body: Any = json.loads(error.read())
    except (OSError, ValueError):
        return f"{path} failed: HTTP {error.code}"
    if isinstance(body, dict):
        inner: Any = cast(dict[str, Any], body).get("error")
        if isinstance(inner, dict):
            message = cast(dict[str, Any], inner).get("message")
            if isinstance(message, str):
                return f"{path} failed: {message}"
    return f"{path} failed: HTTP {error.code}"
