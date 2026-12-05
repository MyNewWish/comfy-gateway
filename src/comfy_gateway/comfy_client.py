"""ComfyClient: everything that talks to a ComfyUI server over HTTP."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, cast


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
