"""`cg doctor`: find ComfyUI, check it answers, probe the GPU and save what was found.

Discovery runs once: what it finds goes to `.env`, and later runs trust it.
They search again only with `--rediscover`, when the saved URL stops answering
(a port scan for a ComfyUI elsewhere on this machine), or when the saved
COMFY_ROOT is gone (the install moved). Settings the user wrote are kept unless
a search replaces the install they describe.
"""

from __future__ import annotations

from pathlib import Path

from comfy_gateway.comfy_client import Health, State, health, scan_ports
from comfy_gateway.config import REMOTE_DISABLED, Config, ConfigError, save_settings
from comfy_gateway.host import (
    DEFAULT_PORT,
    Gpu,
    Install,
    discover,
    probe_gpus,
    search_places,
)
from comfy_gateway.output import ExitCode, Reporter


def run_doctor(project_dir: Path | None, *, rediscover: bool, reporter: Reporter) -> ExitCode:
    try:
        config = Config.load(project_dir)
    except ConfigError as error:
        reporter.item("ERROR", "config", message=str(error))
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
            reporter.item("REDISCOVER", "comfyui", reason=f"nothing answers at {saved_url}")
        ports = tuple(p for p in config.comfy_ports if f"http://127.0.0.1:{p}" not in probed)
        probed.update(scan_ports(ports))
        url = next((u for u, h in probed.items() if h.state is State.UP), saved_url)

    root_gone = config.comfy_root is None or not config.comfy_root.is_dir()
    search_install = rediscover or root_gone
    installs = discover(search_places(config.discovery_roots))
    for install in installs:
        reporter.item("FOUND", str(install.root), kind=install.kind)
    if search_install:
        chosen = installs[0] if installs else None
    else:
        chosen = next((i for i in installs if i.root == config.comfy_root), None)
    if search_install and chosen is None:
        reporter.item(
            "NOT_FOUND",
            "comfyui",
            note="no ComfyUI install found; set COMFY_ROOT, COMFY_PYTHON and COMFY_LAUNCHER "
            "in .env by hand",
        )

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
    _report_gpus(probe_gpus(), reporter)
    return ExitCode.COMFY_DOWN if status.state is State.DOWN else ExitCode.OK


def _remote_doctor(url: str, reporter: Reporter) -> ExitCode:
    """A ComfyUI on another machine: nothing here to discover, and its GPU is not this one's."""
    reporter.item("REMOTE", url, disabled="install,download,restart", note=REMOTE_DISABLED)
    status = health(url)
    _report_health(url, status, reporter)
    reporter.item("SKIPPED", "gpu", reason="ComfyUI runs on another machine")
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
        reporter.item("WARN", "gpu", reason=UNTESTED_GPU)
    for gpu in gpus:
        fields = {"vram_gb": f"{gpu.vram_mib / 1024:.1f}"}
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
