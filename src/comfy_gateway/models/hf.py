"""Hugging Face: file metadata without downloading, gated files, and filename search.

All requests go to `HF_ENDPOINT` (Config.hf_endpoint), which tests point at a
fake. `HF_TOKEN` is sent only to that host (see `fetcher.authorize`).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit

from comfy_gateway.fetcher import authorize
from comfy_gateway.models.catalog import basename

TIMEOUT = 30.0
TRUSTED_ORGS = (
    "Comfy-Org",
    "comfyanonymous",
    "black-forest-labs",
    "stabilityai",
    "stable-diffusion-v1-5",
    "Lightricks",
    "Wan-AI",
    "Qwen",
    "Kijai",
    "city96",
    "lllyasviel",
    "madebyollin",
    "ByteDance",
    "tencent",
    "Kwai-Kolors",
    "ACE-Step",
    "MiniMaxAI",
)
"""Organisations whose repos a filename search may offer; anything else is never suggested."""
SEARCH_LIMIT = 50
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class FileInfo:
    size: int | None
    sha256: str | None


class Gated(Exception):
    """Hugging Face refused the file without (or with this) token; the licence must be accepted."""

    def __init__(self, url: str, licence: str, *, had_token: bool) -> None:
        super().__init__(f"{url} is gated; accept the licence at {licence}")
        self.url = url
        self.licence = licence
        self.had_token = had_token


@dataclass(frozen=True)
class Candidate:
    repo: str
    path: str
    size: int | None
    sha256: str | None
    url: str


class HuggingFace:
    def __init__(self, endpoint: str, token: str | None) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.token = token

    @property
    def tokens(self) -> Mapping[str, str]:
        """Per-host tokens for the Fetcher: HF_TOKEN for this endpoint's host only."""
        return {urlsplit(self.endpoint).netloc.lower(): self.token} if self.token else {}

    def owns(self, url: str) -> bool:
        return url.startswith(self.endpoint + "/")

    def repo_of(self, url: str) -> str | None:
        """`org/name` of a `<endpoint>/<org>/<name>/resolve/...` URL."""
        if not self.owns(url):
            return None
        parts = url[len(self.endpoint) + 1 :].split("/")
        return "/".join(parts[:2]) if len(parts) > 3 and parts[2] == "resolve" else None

    def licence_page(self, url: str) -> str:
        repo = self.repo_of(url)
        return f"{self.endpoint}/{repo}" if repo else url

    def file_info(self, url: str) -> FileInfo:
        """Size and SHA-256 from the resolve URL's headers (LFS metadata), without the bytes.

        Raises `Gated` on 401/403. Other failures give an empty FileInfo.
        """
        request = urllib.request.Request(url, method="HEAD")
        authorize(request, self.tokens)
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=TIMEOUT) as reply:
                headers = reply.headers
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise Gated(url, self.licence_page(url), had_token=bool(self.token)) from error
            if error.code not in (301, 302, 303, 307, 308):
                return FileInfo(None, None)
            headers = error.headers
        except OSError:
            return FileInfo(None, None)
        size = headers.get("X-Linked-Size") or headers.get("Content-Length")
        etag = (headers.get("X-Linked-Etag") or headers.get("ETag") or "").strip('"').lower()
        return FileInfo(
            int(size) if size and size.isdigit() else None,
            etag if _SHA256.match(etag) else None,
        )

    def search(self, filename: str, orgs: tuple[str, ...] = TRUSTED_ORGS) -> list[Candidate]:
        """Files named exactly `filename` in repos of trusted orgs that match its name."""
        base = basename(filename)
        stem = base.rsplit(".", 1)[0]
        query = urllib.parse.urlencode({"search": stem, "limit": SEARCH_LIMIT})
        hits = self._get(f"/api/models?{query}")
        candidates: list[Candidate] = []
        for hit in cast(list[Any], hits) if isinstance(hits, list) else []:
            repo = cast(dict[str, Any], hit).get("id") if isinstance(hit, dict) else None
            if not isinstance(repo, str) or repo.split("/")[0] not in orgs:
                continue
            info = self._get(f"/api/models/{repo}")
            revision = "main"
            if isinstance(info, dict):
                sha = cast(dict[str, Any], info).get("sha")
                revision = sha if isinstance(sha, str) and sha else "main"
            tree = self._get(f"/api/models/{repo}/tree/{revision}?recursive=true")
            for raw in cast(list[Any], tree) if isinstance(tree, list) else []:
                if not isinstance(raw, dict):
                    continue
                item = cast(dict[str, Any], raw)
                path = item.get("path")
                if not isinstance(path, str) or basename(path) != base:
                    continue
                lfs = item.get("lfs")
                lfs_info = cast(dict[str, Any], lfs) if isinstance(lfs, dict) else {}
                size = lfs_info.get("size", item.get("size"))
                oid = lfs_info.get("oid")
                candidates.append(
                    Candidate(
                        repo=repo,
                        path=path,
                        size=size if isinstance(size, int) else None,
                        sha256=oid if isinstance(oid, str) and _SHA256.match(oid) else None,
                        url=f"{self.endpoint}/{repo}/resolve/{revision}/{path}",
                    )
                )
        return candidates

    def api(self, path: str) -> Any:
        """JSON from `<endpoint><path>` (e.g. `/api/models/<repo>?securityStatus=1`), else None."""
        return self._get(path)

    def _get(self, path: str) -> Any:
        request = urllib.request.Request(self.endpoint + path)
        authorize(request, self.tokens)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
                return json.loads(reply.read())
        except (OSError, ValueError):
            return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None
