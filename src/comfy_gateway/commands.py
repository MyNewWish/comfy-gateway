"""The preamble every `cg` command shares: load the Project, reach ComfyUI, report why not.

    NO_PROJECT - detail=<why>                          (exit 1)
    COMFY_DOWN - detail="COMFY_URL is not set; ..."    (exit 7)
    COMFY_DOWN <url> detail=<why>                      (exit 7)

Each helper prints its line and returns None on failure; the caller returns
`ExitCode.ERROR` or `ExitCode.COMFY_DOWN`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.output import Reporter

NO_COMFY_URL = "COMFY_URL is not set; run `cg doctor`"


def load_config(reporter: Reporter, project_dir: Path | None = None) -> Config | None:
    """The Project's Config, or None after a `NO_PROJECT` line."""
    try:
        return Config.load(project_dir)
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return None


def require_comfy(config: Config, reporter: Reporter) -> ComfyClient | None:
    """A client for COMFY_URL, or None after a `COMFY_DOWN` line when it is not set."""
    if not config.comfy_url:
        reporter.item("COMFY_DOWN", "-", detail=NO_COMFY_URL)
        return None
    return ComfyClient(config.comfy_url)


def node_definitions(comfy: ComfyClient, reporter: Reporter) -> dict[str, Any] | None:
    """ComfyUI's node definitions, or None after a `COMFY_DOWN <url>` line."""
    try:
        return comfy.object_info()
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", comfy.url, detail=str(error))
        return None
