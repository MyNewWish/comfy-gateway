"""`cg mcp --stdio`: the MCP server on stdin/stdout for clients without HTTP.

Starts its own Gateway (ComfyUI autostart and Workflow validation as in
`cg serve`) and answers MCP at once; calls wait briefly for ComfyUI and then
answer that it is down. stdout carries only MCP messages: logs go to stderr and
the Data folder's `logs/gateway.log`. Result URLs point at `cg serve` on
CG_HOST:CG_PORT, so they work when that server runs too; paths always work.

Items (stderr-safe, printed only before serving): `NO_PROJECT` (exit 1),
`COMFY_DOWN` when COMFY_URL is not set (exit 7).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import anyio
from mcp.server.stdio import stdio_server

from comfy_gateway.comfy_client import ComfyUnavailable
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.server.gateway import Gateway
from comfy_gateway.server.mcp_server import create_mcp
from comfy_gateway.server.serve_cmd import LOG_FORMAT, gateway_log_handler


def mcp_stdio(project: Path | None, *, reporter: Reporter) -> ExitCode:
    try:
        config = Config.load(project)
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    try:
        gateway = Gateway(config)
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", "-", detail=str(error))
        return ExitCode.COMFY_DOWN

    handlers = _start_logging(config)
    server = create_mcp(gateway)

    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        gateway.start()
        anyio.run(run)
    finally:
        gateway.close()
        for handler in handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()
    return ExitCode.OK


def _start_logging(config: Config) -> list[logging.Handler]:
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    handlers: list[logging.Handler] = [gateway_log_handler(config.logs_dir), console]
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in handlers:
        root.addHandler(handler)
    return handlers
