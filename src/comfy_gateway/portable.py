"""The Windows portable ComfyUI: pick the latest release's build for this GPU, and install it.

ComfyUI's GitHub releases carry `ComfyUI_windows_portable_nvidia[_cuNNN].7z` builds.
The plain `nvidia` build uses the newest CUDA, which drops older cards; a `_cuNNN`
build names an older CUDA that still supports them. The build is chosen by the
GPU's compute capability; a driver too old for it is warned about, not refused.

Nothing here runs unless the user confirmed: `cg doctor` only offers.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from comfy_gateway import host, net
from comfy_gateway.fetcher import download
from comfy_gateway.host import Gpu, unpack_archive
from comfy_gateway.output import gib, progress_meter

RELEASE_REPO = "Comfy-Org/ComfyUI"
FOLDER = "ComfyUI_windows_portable"
"""The folder every portable archive unpacks to."""
UNPACKED_RATIO = 3
"""Unpacked size relative to the archive, for the free-space check."""
NEWEST_CUDA = (13, 0)
"""What the plain `nvidia` build is assumed to use."""
MODERN_CUDA = (12, 8)
"""From this CUDA on, PyTorch builds need compute capability 7.5 (Turing) or newer."""
MIN_DRIVER = {(12, 6): (560, 76), (12, 8): (572, 16), (12, 9): (576, 2), (13, 0): (580, 88)}
"""The oldest Windows NVIDIA driver each CUDA release runs on."""
_ASSET = re.compile(r"^ComfyUI_windows_portable_nvidia(?:_cu(\d\d)(\d))?\.7z$", re.IGNORECASE)


class PortableError(Exception):
    """The portable build cannot be offered or installed; the message says why."""


@dataclass(frozen=True)
class Build:
    """One `nvidia` asset of a release."""

    name: str
    url: str
    size: int
    sha256: str | None
    cuda: tuple[int, int]

    @property
    def min_compute(self) -> tuple[int, int]:
        return (7, 5) if self.cuda >= MODERN_CUDA else (5, 0)

    @property
    def min_driver(self) -> tuple[int, int]:
        known = [c for c in MIN_DRIVER if c <= self.cuda]
        return MIN_DRIVER[max(known)] if known else (0, 0)


@dataclass(frozen=True)
class Offer:
    version: str
    page: str
    build: Build
    dest: Path
    """The folder the portable folder goes into (a drive root by default)."""
    free: int
    needed: int

    @property
    def folder(self) -> Path:
        return self.dest / FOLDER


def plan(api_url: str, gpu: Gpu | None, candidates: list[Path], dest: Path | None = None) -> Offer:
    """The latest release's build for `gpu`, going to `dest` or the roomiest candidate."""
    release = _latest_release(api_url)
    build = choose_build(_builds(release), gpu)
    if build.sha256 is None:
        raise PortableError(f"the release lists no SHA-256 for {build.name}; nothing to verify")
    needed = build.size * (1 + UNPACKED_RATIO)
    if dest is not None:
        folder, free = dest, host.disk_free(dest)
    else:
        roomy = sorted(
            ((host.disk_free(c), c) for c in candidates if c.is_dir()), key=lambda f: -f[0]
        )
        if not roomy:
            raise PortableError("no drive to install to; pass --dest")
        free, folder = roomy[0]
    return Offer(
        version=str(release.get("tag_name") or "latest"),
        page=str(release.get("html_url") or ""),
        build=build,
        dest=folder,
        free=free,
        needed=needed,
    )


def choose_build(builds: list[Build], gpu: Gpu | None) -> Build:
    """The newest-CUDA build this GPU's compute capability supports."""
    if not builds:
        raise PortableError("the latest release has no NVIDIA portable build")
    newest_first = sorted(builds, key=lambda b: b.cuda, reverse=True)
    compute = _version(gpu.compute_cap) if gpu and gpu.compute_cap else None
    if compute is None:
        return newest_first[0]
    for build in newest_first:
        if compute >= build.min_compute:
            return build
    raise PortableError(f"no portable build supports compute capability {gpu and gpu.compute_cap}")


def driver_warning(build: Build, gpu: Gpu | None) -> str | None:
    """Why the GPU's driver may be too old for `build`, if it is."""
    if gpu is None or not gpu.driver:
        return None
    driver = _version(gpu.driver)
    if driver is None or driver >= build.min_driver:
        return None
    needed = ".".join(map(str, build.min_driver))
    cuda = ".".join(map(str, build.cuda))
    return (
        f"NVIDIA driver {gpu.driver} is older than {needed}, which CUDA {cuda} in "
        f"{build.name} needs; update the driver before starting ComfyUI"
    )


def install(offer: Offer) -> Path:
    """Download, verify and unpack the offered build; returns the portable folder.

    The archive is downloaded beside the destination (resuming a `.part` left by an
    earlier try), verified against the release's SHA-256, unpacked into a scratch
    folder and moved into place, so a failure never leaves a half-made install.
    Raises `fetcher.HashMismatch` (nothing unpacked) or `PortableError`.
    """
    if offer.folder.exists():
        raise PortableError(f"{offer.folder} already exists; pass --dest to install elsewhere")
    if offer.free < offer.needed:
        raise PortableError(
            f"{offer.dest} has {gb(offer.free)} GiB free, {gb(offer.needed)} GiB needed"
        )
    assert offer.build.sha256 is not None
    archive = download(
        offer.build.url,
        offer.dest / offer.build.name,
        sha256=offer.build.sha256,
        size=offer.build.size,
        progress=progress_meter(offer.build.name),
    ).path
    scratch = offer.dest / f".cg-unpack-{FOLDER}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    try:
        unpack_archive(archive, scratch)
        unpacked = scratch / FOLDER
        if not unpacked.is_dir():
            raise PortableError(f"{archive.name} did not contain {FOLDER}")
        unpacked.replace(offer.folder)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    archive.unlink()
    return offer.folder


def supported() -> bool:
    """The portable build exists for Windows only."""
    return sys.platform == "win32"


def gb(size: int) -> str:
    """A size in GiB (two decimals), for output."""
    return gib(size, 2)


def _version(text: str) -> tuple[int, int] | None:
    match = re.match(r"^(\d+)(?:\.(\d+))?", text.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _latest_release(api_url: str) -> dict[str, Any]:
    url = f"{api_url}/repos/{RELEASE_REPO}/releases/latest"
    request = net.request(url, headers={"Accept": "application/vnd.github+json"})
    try:
        with net.open_url(request, timeout=30) as reply:
            release = json.loads(reply.read())
    except (OSError, ValueError) as error:
        raise PortableError(f"cannot look up the latest ComfyUI release: {error}") from None
    if not isinstance(release, dict):
        raise PortableError("unexpected reply looking up the latest ComfyUI release")
    return cast("dict[str, Any]", release)


def _builds(release: dict[str, Any]) -> list[Build]:
    builds: list[Build] = []
    assets: list[Any] = release.get("assets") or []
    for raw in assets:
        if not isinstance(raw, dict):
            continue
        asset = cast("dict[str, Any]", raw)
        match = _ASSET.match(str(asset.get("name", "")))
        if not match:
            continue
        digest = str(asset.get("digest") or "")
        major, minor = match.groups()
        builds.append(
            Build(
                name=str(asset["name"]),
                url=str(asset.get("browser_download_url", "")),
                size=int(asset.get("size") or 0),
                sha256=digest.removeprefix("sha256:").lower()
                if digest.startswith("sha256:")
                else None,
                cuda=(int(major), int(minor)) if major else NEWEST_CUDA,
            )
        )
    return builds
