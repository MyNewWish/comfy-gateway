"""`cg serve`: run the server for one Project folder.

Binds `CG_HOST` (default 127.0.0.1) and `CG_PORT` (default 8100), or `--host` and
`--port`. Refuses a non-loopback bind unless `GATEWAY_API_KEY` is set in `.env`,
which then guards every route. Logs go to stderr and to the rotating
`<Data folder>/logs/gateway.log`; each Job also writes `job.log` in its folder,
and a ComfyUI the gateway launched writes its console to `logs/comfyui.log`.

Items: `REFUSED <host> detail=...` (exit 4), `COMFY_DOWN` when COMFY_URL is not
set (exit 7), `NO_PROJECT` (exit 1), else `SERVING <url> auth=on|off` and
`UI <url>/ui` (the test page) before the server runs until interrupted. With
`print_config`, the `CONFIG` client snippets of `client_config` instead, and
nothing is started.
"""

from __future__ import annotations

import ipaddress
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import uvicorn

from comfy_gateway.commands import load_config, require_comfy
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.server.app import UI_PATH, create_app
from comfy_gateway.server.client_config import print_client_config
from comfy_gateway.server.gateway import Gateway

GATEWAY_LOG = "gateway.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 5
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def serve(
    project: Path | None,
    *,
    host: str | None,
    port: int | None,
    reporter: Reporter,
    print_config: bool = False,
) -> ExitCode:
    config = load_config(reporter, project)
    if config is None:
        return ExitCode.ERROR
    host = host or config.serve_host
    port = port or config.serve_port
    key = config.secret("GATEWAY_API_KEY")
    if not is_loopback(host) and not key:
        detail = (
            f"binding {host} exposes ComfyUI to the network; set GATEWAY_API_KEY in .env "
            "or bind 127.0.0.1"
        )
        reporter.item("REFUSED", host, detail=detail)
        return ExitCode.MISSING_SECRET
    if print_config:
        print_client_config(config, host=host, port=port, reporter=reporter)
        return ExitCode.OK
    if require_comfy(config, reporter) is None:
        return ExitCode.COMFY_DOWN
    gateway = Gateway(config)

    handlers = _start_logging(config.logs_dir)
    try:
        gateway.start()
        shown = f"[{host}]" if ":" in host else host
        reporter.item("SERVING", f"http://{shown}:{port}", auth="on" if key else "off")
        reporter.item("UI", f"http://{shown}:{port}{UI_PATH}")
        sys.stdout.flush()
        uvicorn.run(create_app(gateway), host=host, port=port, log_config=None)
    finally:
        gateway.close()
        for handler in handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()
    return ExitCode.OK


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def gateway_log_handler(logs_dir: Path) -> RotatingFileHandler:
    logs_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        logs_dir / GATEWAY_LOG, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    return handler


def _start_logging(logs_dir: Path) -> list[logging.Handler]:
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    handlers: list[logging.Handler] = [gateway_log_handler(logs_dir), console]
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in handlers:
        root.addHandler(handler)
    return handlers
