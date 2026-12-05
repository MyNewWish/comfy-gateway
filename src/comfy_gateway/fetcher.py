"""Fetcher: resumable downloads that land only once their SHA-256 matches.

Bytes go to `<dest>.part`; a broken connection is resumed with an HTTP Range
request (also on a later run, from the `.part` left behind). Only a file whose
SHA-256 matches is renamed to `dest`; a mismatch deletes the `.part`. When no
SHA-256 is known the file lands as downloaded and the caller records its hash.

Secrets: `tokens` maps a host (`netloc`, e.g. `huggingface.co`) to its bearer
token. A token is sent only in requests to that exact host and never follows a
redirect to another one (Hugging Face redirects downloads to its CDN).
"""

from __future__ import annotations

import hashlib
import http.client
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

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


class AuthRequired(DownloadError):
    """The server refused the download (HTTP 401/403): a token is missing or lacks access."""

    def __init__(self, url: str, status: int) -> None:
        super().__init__(f"{url} needs authorization (HTTP {status})")
        self.url = url
        self.status = status


def download(
    url: str,
    dest: Path,
    *,
    sha256: str | None,
    size: int | None = None,
    tokens: Mapping[str, str] | None = None,
) -> Path:
    """Download `url` to `dest`, resuming a partial `.part`, and verify its SHA-256."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    error: Exception | None = None
    for _ in range(ATTEMPTS):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        try:
            _fetch(url, part, have, tokens or {})
        except urllib.error.HTTPError as failure:
            if failure.code in (401, 403):
                raise AuthRequired(url, failure.code) from failure
            if failure.code == 416 and have:
                break  # the `.part` already holds every byte
            if 400 <= failure.code < 500:
                raise DownloadError(f"download of {url} failed: HTTP {failure.code}") from failure
            error = failure
            continue
        except (OSError, http.client.HTTPException) as failure:
            error = failure
            continue
        if size is None or part.stat().st_size >= size:
            break
    else:
        raise DownloadError(f"download of {url} failed: {error}")
    if sha256 is not None:
        actual = file_sha256(part)
        if actual != sha256.lower():
            part.unlink()
            raise HashMismatch(url, sha256.lower(), actual)
    part.replace(dest)
    return dest


def authorize(request: urllib.request.Request, tokens: Mapping[str, str]) -> None:
    """Add the bearer token for the request's own host; it is not kept across redirects."""
    token = tokens.get(urlsplit(request.full_url).netloc.lower())
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")


def _fetch(url: str, part: Path, have: int, tokens: Mapping[str, str]) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    request = urllib.request.Request(url, headers=headers)
    authorize(request, tokens)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
        resumed = have > 0 and reply.status == 206
        with part.open("ab" if resumed else "wb") as f:
            while chunk := reply.read(CHUNK):
                f.write(chunk)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
