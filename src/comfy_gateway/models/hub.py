"""Hugging Face's own downloader (`huggingface_hub`, with Xet), for files on Hugging Face.

Chosen with `cg setup --downloader hf`, `CG_DOWNLOADER=hf` in the environment or
`.env`; the built-in Fetcher is the default and serves every other host. The
package is the optional extra `comfy-gateway[hf]`: when it is chosen but missing,
setup stops with `MISSING_DEPENDENCY` before anything is downloaded.

The file goes to a staging folder in the Data folder (`local_dir`, not the shared
Hugging Face cache, so nothing is stored twice), is hashed there, and is moved
into place only when its SHA-256 matches; a mismatch deletes it. `HF_TOKEN` (from
`.env` only) is passed explicitly; without one, no token is sent, not even one
`huggingface_hub` finds elsewhere on the machine.
"""

from __future__ import annotations

import importlib.util
import shutil
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from comfy_gateway.fetcher import (
    AuthRequired,
    Downloaded,
    DownloadError,
    HashMismatch,
    file_sha256,
)

INSTALL = "uv sync --extra hf"
"""How to add the extra in a checkout; an installed tool takes `comfy-gateway[hf]`."""


@dataclass(frozen=True)
class HubFile:
    repo: str
    revision: str
    path: str


def available() -> bool:
    """Whether `huggingface_hub` can be imported."""
    return importlib.util.find_spec("huggingface_hub") is not None


def hub_file(url: str, endpoint: str) -> HubFile | None:
    """Repo, revision and file path of a `<endpoint>/<org>/<name>/resolve/<rev>/<path>` URL."""
    base = endpoint.rstrip("/") + "/"
    if not url.startswith(base):
        return None
    parts = urllib.parse.urlsplit(url[len(base) :]).path.split("/")
    if len(parts) < 5 or parts[2] != "resolve" or not all(parts):
        return None
    unquoted = [urllib.parse.unquote(p) for p in parts]
    return HubFile("/".join(unquoted[:2]), unquoted[3], "/".join(unquoted[4:]))


def download(
    url: str, dest: Path, *, sha256: str | None, endpoint: str, token: str | None, staging: Path
) -> Downloaded:
    """Download a Hugging Face `url` with `huggingface_hub` and land it on a SHA-256 match."""
    file = hub_file(url, endpoint)
    if file is None:
        raise DownloadError(f"{url} is not a Hugging Face file URL")
    staging.mkdir(parents=True, exist_ok=True)
    got = fetch_file(file, endpoint=endpoint, local_dir=staging, token=token)
    actual = file_sha256(got)
    if sha256 is not None and actual != sha256.lower():
        got.unlink()
        raise HashMismatch(url, sha256.lower(), actual)
    size = got.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(got), str(dest))
    return Downloaded(dest, actual, size)


def fetch_file(file: HubFile, *, endpoint: str, local_dir: Path, token: str | None) -> Path:
    """The one call into `huggingface_hub` (tests replace it): the file in `local_dir`."""
    from huggingface_hub import (  # its `user_agent: dict` is untyped
        hf_hub_download,  # pyright: ignore[reportUnknownVariableType]
    )
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    url = f"{endpoint}/{file.repo}/resolve/{file.revision}/{file.path}"
    try:
        path = hf_hub_download(
            repo_id=file.repo,
            filename=file.path,
            revision=file.revision,
            local_dir=local_dir,
            endpoint=endpoint,
            token=token or False,
        )
    except GatedRepoError as error:
        raise AuthRequired(url, 401) from error
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", None)
        if status in (401, 403):
            raise AuthRequired(url, status) from error
        raise DownloadError(f"download of {url} failed: {error}") from error
    except OSError as error:
        raise DownloadError(f"download of {url} failed: {error}") from error
    return Path(str(path))
