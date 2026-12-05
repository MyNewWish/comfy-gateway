"""The content-hash input store and the once-per-hash upload to ComfyUI.

A reference input (local path, http(s) URL or base64) is stored in the Data
folder as `inputs/<sha256><ext>` and uploaded to ComfyUI's input folder as
`cg/<first 16 hex digits><ext>` once per ComfyUI: a cache file remembers what was
uploaded, and the upload itself uses `overwrite=false`, so concurrent Jobs never
overwrite each other's inputs.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import mimetypes
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.jobs.media import EXTENSIONS, sniff
from comfy_gateway.jsonfile import write_json

UPLOAD_SUBFOLDER = "cg"
UPLOAD_CACHE = "uploaded.json"
MAX_INPUT_BYTES = 1024**3
URL_TIMEOUT = 60.0


class InputRejected(ValueError):
    """A reference input that cannot be used: outside ALLOWED_INPUT_DIRS, unreadable, ..."""


@dataclass(frozen=True)
class StoredInput:
    sha256: str
    path: Path
    source: str
    """How the client gave it: path, url or base64."""

    @property
    def upload_name(self) -> str:
        return f"{self.sha256[:16]}{self.path.suffix}"


class InputStore:
    """Inputs by content hash in `inputs_dir`; local paths only from `allowed_dirs`."""

    _lock = threading.Lock()

    def __init__(self, inputs_dir: Path, allowed_dirs: tuple[Path, ...]) -> None:
        self.inputs_dir = inputs_dir
        self.allowed_dirs = tuple(d.resolve() for d in allowed_dirs)

    def store(self, value: str) -> StoredInput:
        """Store a client-given input; raises InputRejected."""
        if value.startswith("data:"):
            header, _, payload = value.partition(",")
            mime = header[5:].split(";", 1)[0]
            return self._keep(_decode(payload), "base64", mimetypes.guess_extension(mime))
        if value.startswith(("http://", "https://")):
            return self._fetch(value)
        if _looks_like_path(value):
            return self._read_path(Path(value))
        return self._keep(_decode(value), "base64", None)

    def _read_path(self, path: Path) -> StoredInput:
        try:
            resolved = path.expanduser().resolve(strict=True)
        except OSError as error:
            raise InputRejected(f"{path} does not exist") from error
        if not any(resolved.is_relative_to(d) for d in self.allowed_dirs):
            raise InputRejected(f"{path} is outside ALLOWED_INPUT_DIRS")
        if not resolved.is_file():
            raise InputRejected(f"{path} is not a file")
        return self._keep(resolved.read_bytes(), "path", resolved.suffix)

    def _fetch(self, url: str) -> StoredInput:
        request = urllib.request.Request(url, headers={"User-Agent": "comfy-gateway"})
        try:
            with urllib.request.urlopen(request, timeout=URL_TIMEOUT) as response:
                data = response.read(MAX_INPUT_BYTES + 1)
                mime = response.headers.get_content_type()
        except (OSError, urllib.error.URLError, ValueError) as error:
            raise InputRejected(f"cannot fetch {url}: {error}") from error
        if len(data) > MAX_INPUT_BYTES:
            raise InputRejected(f"{url} is larger than {MAX_INPUT_BYTES} bytes")
        suffix = Path(urllib.parse.urlparse(url).path).suffix
        return self._keep(data, "url", suffix or mimetypes.guess_extension(mime))

    def _keep(self, data: bytes, source: str, suffix: str | None) -> StoredInput:
        if not data:
            raise InputRejected("the input is empty")
        fmt = sniff(data)
        ext = EXTENSIONS[fmt] if fmt else (suffix or ".bin").lower()
        digest = hashlib.sha256(data).hexdigest()
        path = self.inputs_dir / f"{digest}{ext}"
        if not path.exists():
            self.inputs_dir.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
            partial.write_bytes(data)
            partial.replace(path)
        return StoredInput(digest, path, source)


class UploadCache:
    """`<Data>/inputs/uploaded.json`: `{comfy_url: {sha256: uploaded name}}`.

    The only reader and writer of that file (Jobs record uploads, `cg gc` prunes
    them). Hold `lock` around a read-modify-write.
    """

    lock = threading.Lock()

    def __init__(self, inputs_dir: Path) -> None:
        self.path = inputs_dir / UPLOAD_CACHE

    def read(self) -> dict[str, dict[str, str]]:
        """The cache; empty when missing or unreadable. Entries that are not names are dropped."""
        try:
            data: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        cache: dict[str, dict[str, str]] = {}
        for url, entries in cast(dict[Any, Any], data).items():
            if isinstance(entries, dict):
                cache[str(url)] = {
                    str(k): v
                    for k, v in cast(dict[Any, Any], entries).items()
                    if isinstance(v, str)
                }
        return cache

    def write(self, cache: dict[str, dict[str, str]]) -> None:
        """Replace the cache, dropping ComfyUIs with no entries left."""
        write_json(self.path, {url: e for url, e in cache.items() if e}, atomic=True)


class Uploader:
    """Uploads stored inputs to one ComfyUI, once per content hash."""

    def __init__(self, client: ComfyClient, inputs_dir: Path) -> None:
        self.client = client
        self.cache = UploadCache(inputs_dir)

    def upload(self, stored: StoredInput) -> str:
        """The name to put in the workflow (`cg/<hash>.<ext>`), uploading if not yet done."""
        with self.cache.lock:
            cache = self.cache.read()
            known = cache.get(self.client.url, {}).get(stored.sha256)
            if known:
                return known
            name = self.client.upload(
                stored.path.read_bytes(),
                stored.upload_name,
                subfolder=UPLOAD_SUBFOLDER,
                overwrite=False,
            )
            cache.setdefault(self.client.url, {})[stored.sha256] = name
            self.cache.write(cache)
            return name


def _looks_like_path(value: str) -> bool:
    if "\n" in value or len(value) > 4096:
        return False
    return Path(value).is_absolute() or "\\" in value or "." in value or value.startswith("~")


def _decode(payload: str) -> bytes:
    try:
        return base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError) as error:
        raise InputRejected("the input is not a path, an http(s) URL or base64") from error
