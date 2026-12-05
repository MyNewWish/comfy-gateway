"""ComfyClient: everything that talks to a ComfyUI server over HTTP."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, cast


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
