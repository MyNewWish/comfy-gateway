"""Fetcher: resumable downloads that land only once their SHA-256 matches.

Bytes go to `<dest>.part`; a broken connection is resumed with an HTTP Range
request (also on a later run, from the `.part` left behind). Only a file whose
SHA-256 matches is renamed to `dest`; a mismatch deletes the `.part`.
"""

from __future__ import annotations

import hashlib
import http.client
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024
ATTEMPTS = 5
TIMEOUT = 60.0


class DownloadError(Exception):
    """The download failed; a `.part` may remain for the next try to resume."""


class HashMismatch(DownloadError):
    """The downloaded bytes are not the expected ones; the `.part` was deleted."""

    def __init__(self, url: str, expected: str, actual: str) -> None:
        super().__init__(f"SHA-256 of {url} is {actual}, expected {expected}")
        self.expected = expected
        self.actual = actual


def download(url: str, dest: Path, *, sha256: str, size: int | None = None) -> Path:
    """Download `url` to `dest`, resuming a partial `.part`, and verify its SHA-256."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    error: Exception | None = None
    for _ in range(ATTEMPTS):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        try:
            _fetch(url, part, have)
        except (OSError, http.client.HTTPException) as failure:
            error = failure
            continue
        if size is None or part.stat().st_size >= size:
            break
    else:
        raise DownloadError(f"download of {url} failed: {error}")
    actual = _sha256(part)
    if actual != sha256.lower():
        part.unlink()
        raise HashMismatch(url, sha256.lower(), actual)
    part.replace(dest)
    return dest


def _fetch(url: str, part: Path, have: int) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
        resumed = have > 0 and reply.status == 206
        with part.open("ab" if resumed else "wb") as f:
            while chunk := reply.read(CHUNK):
                f.write(chunk)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
