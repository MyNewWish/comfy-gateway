"""`cg doctor`: find ComfyUI, check it answers, probe the GPU and save what was found.

Discovery runs once: what it finds goes to `.env`, and later runs trust it.
They search again only with `--rediscover`, when the saved URL stops answering
(a port scan for a ComfyUI elsewhere on this machine), or when the saved
COMFY_ROOT is gone (the install moved). A search first asks the ComfyUI that
answers on this machine where it runs from (its listening process), then looks
in the usual places. Settings the user wrote are kept unless a search replaces
the install they describe.
"""

from __future__ import annotations

import sys
import urllib.parse
from collections.abc import Callable
from pathlib import Path

from comfy_gateway import portable
from comfy_gateway.comfy_client import Health, State, health, scan_ports
from comfy_gateway.commands import load_config
from comfy_gateway.config import REMOTE_DISABLED, Config, save_settings
from comfy_gateway.fetcher import DownloadError, HashMismatch
from comfy_gateway.host import (
    DEFAULT_PORT,
    Gpu,
    Install,
    SearchPlaces,
    UnpackError,
    discover,
    probe_gpus,
    running_install,
    search_places,
)
from comfy_gateway.models.vram import manifest_model_bytes, rate_vram
from comfy_gateway.output import ExitCode, Reporter, ask, gib
from comfy_gateway.trust import manifests


def run_doctor(
    project_dir: Path | None,
    *,
    rediscover: bool,
    reporter: Reporter,
    install_portable: bool = False,
    dest: Path | None = None,
) -> ExitCode:
    config = load_config(reporter, project_dir)
    if config is None:
        return ExitCode.ERROR
    if config.comfy_url and config.comfy_is_remote:
        return _remote_doctor(config.comfy_url, reporter)

    probed: dict[str, Health] = {}

    def probe(url: str) -> Health:
        if url not in probed:
            probed[url] = health(url)
        return probed[url]

    saved_url = None if rediscover else config.comfy_url
    url = saved_url
    if saved_url is None or probe(saved_url).state is State.DOWN:
        if saved_url:
            reporter.item("REDISCOVER", "comfyui", detail=f"nothing answers at {saved_url}")
        ports = tuple(p for p in config.comfy_ports if f"http://127.0.0.1:{p}" not in probed)
        probed.update(scan_ports(ports))
        url = next((u for u, h in probed.items() if h.state is State.UP), saved_url)

    root_gone = config.comfy_root is None or not config.comfy_root.is_dir()
    search_install = rediscover or root_gone
    places = search_places(config.discovery_roots)
    installs = discover(places)
    running = _running_install(url, probe) if search_install else None
    if running is not None:
        pid, serving = running
        reporter.item("RUNNING", str(serving.root), kind=serving.kind, pid=str(pid))
        # The install that answers wins over any found by searching the usual places.
        installs = [serving, *(i for i in installs if i.root != serving.root)]
    for install in installs:
        reporter.item("FOUND", str(install.root), kind=install.kind)
    if search_install:
        chosen = installs[0] if installs else None
    else:
        chosen = next((i for i in installs if i.root == config.comfy_root), None)
    gpus = probe_gpus()
    if search_install and chosen is None:
        reporter.item(
            "NOT_FOUND",
            "comfyui",
            note="no ComfyUI install found; set COMFY_ROOT, COMFY_PYTHON and COMFY_LAUNCHER "
            "in .env by hand",
        )
        portable = _offer_portable(
            config, gpus, places.folders, install=install_portable, dest=dest, reporter=reporter
        )
        if isinstance(portable, ExitCode):
            return portable
        if portable is not None:
            # found the way any install is, also when --dest put it outside the search places
            where = SearchPlaces((portable.parent.parent, *places.folders), places.homes)
            chosen = next((i for i in discover(where) if i.root == portable), None)
            if chosen is not None:
                reporter.item("FOUND", str(chosen.root), kind=chosen.kind)
    elif install_portable:
        reporter.item("SKIPPED", "portable", detail="a ComfyUI install was already found")

    if url is None:
        url = (
            config.comfy_url
            or (chosen.default_url if chosen else None)
            or f"http://127.0.0.1:{DEFAULT_PORT}"
        )
    settings = _install_settings(chosen, config, replace=search_install)
    settings["COMFY_URL"] = url
    for name in save_settings(config.project_dir, settings):
        reporter.item("SAVED", name, value=settings[name])

    status = probe(url)
    _report_health(url, status, reporter)
    _report_gpus(gpus, reporter)
    for found in manifests(config):
        rate_vram(
            found.workflow,
            found.manifest,
            manifest_model_bytes(found.manifest),
            gpus,
            reporter,
        )
    return ExitCode.COMFY_DOWN if status.state is State.DOWN else ExitCode.OK


def _running_install(url: str | None, probe: Callable[[str], Health]) -> tuple[int, Install] | None:
    """The install behind a ComfyUI answering on this machine, found through its process."""
    if url is None:
        return None
    parts = urllib.parse.urlsplit(url)
    if parts.hostname not in LOOPBACK or parts.port is None:
        return None
    if probe(url).state is State.DOWN:
        return None
    return running_install(parts.port)


LOOPBACK = ("127.0.0.1", "localhost", "::1")


INSTALL_BY_HAND = (
    "automatic install is Windows-only; install the ComfyUI Desktop app "
    "(https://www.comfy.org/download) or follow ComfyUI's manual install "
    "(https://github.com/comfyanonymous/ComfyUI#manual-install-windows-linux), "
    "then run `cg doctor` again"
)
CONFIRM_COMMAND = "cg doctor --install-portable"


def _offer_portable(
    config: Config,
    gpus: list[Gpu],
    candidates: tuple[Path, ...],
    *,
    install: bool,
    dest: Path | None,
    reporter: Reporter,
) -> Path | ExitCode | None:
    """Offer the portable build; install it only if the user confirmed.

    Confirmation is `--install-portable`, or a yes typed at the prompt when stdin is
    a terminal. Returns the new ComfyUI root, None when nothing was installed, or the
    exit code of a failed install.
    """
    if sys.platform != "win32":
        reporter.item("INSTALL_HINT", "comfyui", note=INSTALL_BY_HAND)
        return None
    gpu = gpus[0] if gpus else None
    try:
        offer = portable.plan(config.github_api_url, gpu, list(candidates), dest)
    except portable.PortableError as error:
        reporter.item("WARN", "portable", detail=str(error))
        return ExitCode.ERROR if install else None
    build = offer.build
    reporter.item(
        "OFFER",
        "portable",
        asset=build.name,
        version=offer.version,
        size_gb=portable.gb(build.size),
        sha256=build.sha256 or "",
        dest=str(offer.folder),
        free_gb=portable.gb(offer.free),
        needed_gb=portable.gb(offer.needed),
        url=build.url,
        confirm=CONFIRM_COMMAND,
    )
    warning = portable.driver_warning(build, gpu)
    if warning:
        reporter.item("WARN", "driver", detail=warning)
    question = (
        f"Download {build.name} ({portable.gb(build.size)} GiB) and unpack it into {offer.folder}?"
    )
    if not (install or ask(question)):
        return None
    try:
        folder = portable.install(offer)
    except HashMismatch as error:
        reporter.item(
            "HASH_MISMATCH",
            build.name,
            expected=error.expected,
            actual=error.actual,
            note="download deleted; nothing was unpacked",
        )
        return ExitCode.ERROR
    except (portable.PortableError, DownloadError, UnpackError, OSError) as error:
        reporter.item("INSTALL_FAILED", "portable", detail=str(error))
        return ExitCode.ERROR
    reporter.item("INSTALLED", str(folder), asset=build.name, sha256=build.sha256 or "")
    return folder / "ComfyUI"


def _remote_doctor(url: str, reporter: Reporter) -> ExitCode:
    """A ComfyUI on another machine: nothing here to discover, and its GPU is not this one's."""
    reporter.item("REMOTE", url, disabled="install,download,restart", note=REMOTE_DISABLED)
    status = health(url)
    _report_health(url, status, reporter)
    reporter.item("SKIPPED", "gpu", detail="ComfyUI runs on another machine")
    return ExitCode.COMFY_DOWN if status.state is State.DOWN else ExitCode.OK


def _install_settings(install: Install | None, config: Config, *, replace: bool) -> dict[str, str]:
    """The install's settings: all of them for a new install, else only the missing ones."""
    if install is None:
        return {}
    found = {
        "COMFY_ROOT": install.root,
        "COMFY_PYTHON": install.python,
        "COMFY_LAUNCHER": install.launcher,
    }
    current = {
        "COMFY_ROOT": config.comfy_root,
        "COMFY_PYTHON": config.comfy_python,
        "COMFY_LAUNCHER": config.comfy_launcher,
    }
    return {
        name: str(value)
        for name, value in found.items()
        if value is not None and (replace or current[name] is None)
    }


UNTESTED_GPU = (
    "no NVIDIA GPU found (nvidia-smi missing or failing); AMD, Apple and other GPUs are "
    "untested: workflows may still run, but slowly or not at all"
)


def _report_gpus(gpus: list[Gpu], reporter: Reporter) -> None:
    """The GPU check informs and warns; it never blocks."""
    if not gpus:
        reporter.item("WARN", "gpu", detail=UNTESTED_GPU)
    for gpu in gpus:
        fields = {"vram_gb": gib(gpu.vram_mib * 1024**2)}
        if gpu.driver:
            fields["driver"] = gpu.driver
        if gpu.compute_cap:
            fields["compute_cap"] = gpu.compute_cap
        reporter.item("GPU", gpu.name, **fields)


def _report_health(url: str, status: Health, reporter: Reporter) -> None:
    fields = {"url": url}
    if status.version:
        fields["version"] = status.version
    reporter.item("COMFY", status.state.value, **fields)
