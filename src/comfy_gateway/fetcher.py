"""Fetcher: resumable downloads that land only once their SHA-256 matches.

Bytes go to `<dest>.part`. The first request asks for the first piece
(`Range: bytes=0-<piece_size - 1>`). A server that answers `206` with a total
larger than one piece gets the rest as ranged pieces fetched by a pool of
workers, each piece retried on its own; which pieces are done is kept in
`<dest>.part.pieces`, so a later run fetches only the missing ones. A server
that ignores the Range (`200`) streams the whole file, and a broken stream is
resumed with an HTTP Range request (also on a later run, from the `.part` left
behind without a piece record). The `.part` is
always hashed before it is renamed to `dest`: when a SHA-256 is expected only a
match lands (a mismatch deletes the `.part`); when none is known (a URL the user
gave, a GitHub archive) the file lands with the hash it has, which `download`
returns so the caller records it (Manifest) and prints it, and every later
install of that file is verified against it.

Secrets: `tokens` maps a site's base URL (e.g. `https://huggingface.co`,
`https://civitai.com`) to its bearer token. A token is sent only in requests to
that exact scheme and host, under the base URL's path, and never follows a
redirect (Hugging Face and Civitai redirect downloads to their CDNs). The
pieces go to the URL the first request was redirected to, so they carry a token
only when that URL is still the token's own site.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from comfy_gateway import net

CHUNK = 1024 * 1024
ATTEMPTS = 5
TIMEOUT = 60.0
PIECE_SIZE = 16 * 1024 * 1024
"""Bytes per ranged piece (as iv-studio's downloader)."""
WORKERS = 16
"""Pieces fetched at once by default (`CG_DOWNLOAD_WORKERS`)."""
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")

Progress = Callable[[int, "int | None"], None]
"""Called with the bytes in the `.part` so far and the total, when known."""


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
    workers: int = WORKERS,
    piece_size: int = PIECE_SIZE,
    progress: Progress | None = None,
) -> Downloaded:
    """Download `url` to `dest` (in pieces when the server allows), resume, verify its SHA-256."""
    part = dest.with_name(dest.name + ".part")
    record = dest.with_name(dest.name + ".part.pieces")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pieces = _Pieces.load(record, part, piece_size, size)
    sites = tokens or {}
    error: Exception | None = None
    for _ in range(ATTEMPTS):
        try:
            if pieces is not None:
                if pieces.missing():
                    pieces.fetch(url, sites, workers, progress)
                break
            have = part.stat().st_size if part.exists() else 0
            if size is not None and have >= size:
                break
            if have:
                _fetch(url, part, have, sites, progress, size)
            else:
                pieces = _first(url, part, record, sites, piece_size, progress, size)
                if pieces is not None:
                    pieces.fetch(url, sites, workers, progress)
                    break
            if size is None or part.stat().st_size >= size:
                break
        except urllib.error.HTTPError as failure:
            if pieces is not None and pieces.url and failure.url != url:
                pieces.url = ""  # the redirected piece URL may have expired: resolve it again
                error = failure
                continue
            if failure.code in (401, 403):
                raise AuthRequired(url, failure.code) from failure
            if failure.code == 416 and pieces is None and part.exists():
                break  # the `.part` already holds every byte
            if 400 <= failure.code < 500:
                raise DownloadError(f"download of {url} failed: HTTP {failure.code}") from failure
            error = failure
        except (OSError, http.client.HTTPException) as failure:
            error = failure
    else:
        raise DownloadError(f"download of {url} failed: {error}")
    if pieces is not None and pieces.missing():
        raise DownloadError(f"download of {url} failed: {error}")
    actual = file_sha256(part)
    record.unlink(missing_ok=True)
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


def _fetch(
    url: str,
    part: Path,
    have: int,
    tokens: Mapping[str, str],
    progress: Progress | None,
    size: int | None,
) -> None:
    """One stream from `have` on (a Range request when resuming) appended to the `.part`."""
    headers = {"Range": f"bytes={have}-"} if have else {}
    request = net.request(url, headers=headers)
    authorize(request, tokens)
    with net.open_url(request, timeout=TIMEOUT) as reply:
        resumed = have > 0 and reply.status == 206
        _stream(reply, part, "ab" if resumed else "wb", have if resumed else 0, progress, size)


def _stream(
    reply: Any, part: Path, mode: str, have: int, progress: Progress | None, size: int | None
) -> None:
    length = reply.headers.get("Content-Length")
    got = 0
    with part.open(mode) as f:
        while chunk := reply.read(CHUNK):
            f.write(chunk)
            got += len(chunk)
            if progress is not None:
                progress(have + got, size)
    # urllib ends a body cut short without an error; resume it instead of landing it.
    if length is not None and length.isdigit() and got < int(length):
        raise http.client.IncompleteRead(b"", int(length) - got)


def _first(
    url: str,
    part: Path,
    record: Path,
    tokens: Mapping[str, str],
    piece_size: int,
    progress: Progress | None,
    size: int | None,
) -> _Pieces | None:
    """Ask for the first piece; the pieces still to fetch when the server allows ranges.

    A `200` (Range ignored) or a file of one piece is streamed into the `.part` as a
    single stream and gives None.
    """
    request = net.request(url, headers={"Range": f"bytes=0-{piece_size - 1}"})
    authorize(request, tokens)
    with net.open_url(request, timeout=TIMEOUT) as reply:
        spans = _CONTENT_RANGE.match(reply.headers.get("Content-Range") or "")
        total = int(spans.group(3)) if reply.status == 206 and spans else None
        if total is None or total <= piece_size or spans is None or spans.group(1) != "0":
            _stream(reply, part, "wb", 0, progress, size if total is None else total)
            return None
        pieces = _Pieces.start(record, part, piece_size, total, str(reply.geturl()))
        pieces.write(0, reply, progress)
    return pieces


class _Pieces:
    """A `.part` filled by ranged pieces, and its record of the pieces already written."""

    def __init__(
        self, record: Path, part: Path, piece_size: int, total: int, done: set[int], url: str
    ) -> None:
        self.record = record
        self.part = part
        self.piece_size = piece_size
        self.total = total
        self.done = done
        self.url = url
        """Where the pieces are fetched: the first request's URL after redirects."""
        self._lock = threading.Lock()

    @classmethod
    def start(cls, record: Path, part: Path, piece_size: int, total: int, url: str) -> _Pieces:
        with part.open("wb") as f:
            f.truncate(total)
        pieces = cls(record, part, piece_size, total, set(), url)
        pieces._save()
        return pieces

    @classmethod
    def load(cls, record: Path, part: Path, piece_size: int, size: int | None) -> _Pieces | None:
        """The pieces of an earlier run, or None (a stale record is deleted with its `.part`)."""
        if not record.exists():
            return None
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
            total, pieces_of = int(data["total"]), int(data["piece_size"])
            done = {int(i) for i in data["done"]}
        except (OSError, ValueError, KeyError, TypeError):
            total, pieces_of, done = -1, -1, set[int]()
        if (
            pieces_of != piece_size
            or (size is not None and size != total)
            or not part.exists()
            or part.stat().st_size != total
        ):
            record.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
            return None
        return cls(record, part, piece_size, total, done, "")

    @property
    def count(self) -> int:
        return -(-self.total // self.piece_size)

    def missing(self) -> list[int]:
        return [i for i in range(self.count) if i not in self.done]

    def span(self, index: int) -> tuple[int, int]:
        start = index * self.piece_size
        return start, min(start + self.piece_size, self.total) - 1

    def fetch(
        self, url: str, tokens: Mapping[str, str], workers: int, progress: Progress | None
    ) -> None:
        """Fetch every missing piece, resolving `url` (following redirects) when not yet done."""
        rest = self.missing()
        if not self.url:
            first = rest.pop(0)
            start, end = self.span(first)
            request = net.request(url, headers={"Range": f"bytes={start}-{end}"})
            authorize(request, tokens)
            with net.open_url(request, timeout=TIMEOUT) as reply:
                if reply.status != 206 or not _CONTENT_RANGE.match(
                    reply.headers.get("Content-Range") or ""
                ):
                    raise DownloadError(f"{url} no longer answers ranged requests")
                self.url = str(reply.geturl())
                self.write(first, reply, progress)
        if not rest:
            return
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(rest)))) as pool:
            failures = [
                f.exception() for f in [pool.submit(self._piece, i, tokens, progress) for i in rest]
            ]
        for failure in failures:
            if failure is not None:
                raise failure

    def _piece(self, index: int, tokens: Mapping[str, str], progress: Progress | None) -> None:
        """One piece, retried on its own; an HTTP error (e.g. an expired URL) is not retried."""
        start, end = self.span(index)
        failure: Exception | None = None
        for _ in range(ATTEMPTS):
            request = net.request(self.url, headers={"Range": f"bytes={start}-{end}"})
            authorize(request, tokens)
            try:
                with net.open_url(request, timeout=TIMEOUT) as reply:
                    if reply.status != 206:
                        raise DownloadError(f"{self.url} ignored the Range of a piece")
                    self.write(index, reply, progress)
                return
            except urllib.error.HTTPError:
                raise
            except (OSError, http.client.HTTPException) as error:
                failure = error
        assert failure is not None
        raise failure

    def write(self, index: int, reply: Any, progress: Progress | None) -> None:
        start, end = self.span(index)
        expected = end - start + 1
        got = 0
        with self.part.open("r+b") as f:
            f.seek(start)
            while got < expected and (chunk := reply.read(min(CHUNK, expected - got))):
                f.write(chunk)
                got += len(chunk)
        if got < expected:
            raise http.client.IncompleteRead(b"", expected - got)
        with self._lock:
            self.done.add(index)
            self._save()
            if progress is not None:
                progress(sum(self._length(i) for i in self.done), self.total)

    def _length(self, index: int) -> int:
        start, end = self.span(index)
        return end - start + 1

    def _save(self) -> None:
        data = {"total": self.total, "piece_size": self.piece_size, "done": sorted(self.done)}
        scratch = self.record.with_name(self.record.name + ".tmp")
        scratch.write_text(json.dumps(data), encoding="utf-8")
        scratch.replace(self.record)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
