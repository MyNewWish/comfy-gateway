"""Fetcher: resumable downloads that land only once their SHA-256 matches.

Bytes go to `<dest>.part`; a broken connection is resumed with an HTTP Range
request (also on a later run, from the `.part` left behind). The `.part` is
always hashed before it is renamed to `dest`: when a SHA-256 is expected only a
match lands (a mismatch deletes the `.part`); when none is known (a URL the user
gave, a GitHub archive) the file lands with the hash it has, which `download`
returns so the caller records it (Manifest) and prints it, and every later
install of that file is verified against it.

Secrets: `tokens` maps a site's base URL (e.g. `https://huggingface.co`,
`https://civitai.com`) to its bearer token. A token is sent only in requests to
that exact scheme and host, under the base URL's path, and never follows a
redirect (Hugging Face and Civitai redirect downloads to their CDNs).
"""

from __future__ import annotations

import hashlib
import http.client
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from comfy_gateway import net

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


@dataclass(frozen=True)
class Downloaded:
    path: Path
    sha256: str
    """The landed file's SHA-256, computed before it was moved into place."""
    size: int


def download(
    url: str,
    dest: Path,
    *,
    sha256: str | None,
    size: int | None = None,
    tokens: Mapping[str, str] | None = None,
) -> Downloaded:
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
    actual = file_sha256(part)
    if sha256 is not None and actual != sha256.lower():
        part.unlink()
        raise HashMismatch(url, sha256.lower(), actual)
    landed = part.stat().st_size
    part.replace(dest)
    return Downloaded(dest, actual, landed)


def authorize(request: urllib.request.Request, tokens: Mapping[str, str]) -> None:
    """Add the bearer token for the request's own site; it is not kept across redirects."""
    token = token_for(request.full_url, tokens)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")


def token_for(url: str, tokens: Mapping[str, str]) -> str | None:
    """The token of the base URL (`https://host[/path]`) that `url` lies under, if any."""
    target = urlsplit(url)
    for base, token in tokens.items():
        site = urlsplit(base)
        prefix = site.path.rstrip("/")
        if (
            site.scheme == target.scheme
            and site.netloc.lower() == target.netloc.lower()
            and (not prefix or target.path == prefix or target.path.startswith(prefix + "/"))
        ):
            return token
    return None


def _fetch(url: str, part: Path, have: int, tokens: Mapping[str, str]) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    request = net.request(url, headers=headers)
    authorize(request, tokens)
    with net.open_url(request, timeout=TIMEOUT) as reply:
        resumed = have > 0 and reply.status == 206
        length = reply.headers.get("Content-Length")
        got = 0
        with part.open("ab" if resumed else "wb") as f:
            while chunk := reply.read(CHUNK):
                f.write(chunk)
                got += len(chunk)
    # urllib ends a body cut short without an error; resume it instead of landing it.
    if length is not None and length.isdigit() and got < int(length):
        raise http.client.IncompleteRead(b"", int(length) - got)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
