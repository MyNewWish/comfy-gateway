"""`cg serve --print-config`: how MCP clients and OpenAI SDK scripts connect.

One `CONFIG <client> transport=http|stdio ...` item per snippet; with
`GATEWAY_API_KEY` set the HTTP snippets carry `auth=on` and refer to the key as
the environment variable `GATEWAY_API_KEY` (the value itself is never printed).
Nothing is started and ComfyUI is not needed.

- `claude-code`: `command=` a `claude mcp add` command line.
- `codex`: stdio `command=` a `codex mcp add` command line; HTTP `file=` Codex's
  config file and `toml=` the table to add to it.
- `cursor`, `claude-desktop`: `file=` the client's config file and `json=` the
  object to merge into it.
- `openai-sdk`: `base_url=` and `python=` a client constructor.
"""

from __future__ import annotations

import json
import shlex
from typing import Any

from comfy_gateway.config import Config
from comfy_gateway.output import Reporter

SERVER_NAME = "comfy-gateway"
KEY_NAME = "GATEWAY_API_KEY"
CLAUDE_DESKTOP_FILE = "claude_desktop_config.json"
CURSOR_FILE = ".cursor/mcp.json"
CODEX_FILE = "~/.codex/config.toml"
KEY_NOTE = f"set the environment variable {KEY_NAME} to the value in the Project's .env"


def print_client_config(config: Config, *, host: str, port: int, reporter: Reporter) -> None:
    base = f"http://{_client_host(host)}:{port}"
    mcp_url = f"{base}/mcp"
    has_key = config.secret(KEY_NAME) is not None
    http: dict[str, str] = {"transport": "http", "auth": "on" if has_key else "off"}
    if has_key:
        http["note"] = KEY_NOTE
    project = config.project_dir.as_posix()
    stdio_command = ["uv", "run", "--directory", project, "cg", "mcp", "--stdio"]

    claude_http = f"claude mcp add --transport http {SERVER_NAME} {mcp_url}"
    if has_key:
        claude_http += f' --header "Authorization: Bearer ${{{KEY_NAME}}}"'
    reporter.item("CONFIG", "claude-code", **http, command=claude_http)
    reporter.item(
        "CONFIG",
        "claude-code",
        transport="stdio",
        command=shlex.join(["claude", "mcp", "add", SERVER_NAME, "--", *stdio_command]),
    )

    # A JSON string of ASCII text is also a TOML basic string.
    codex_http = f"[mcp_servers.{SERVER_NAME}]\nurl = {json.dumps(mcp_url)}\n"
    if has_key:
        codex_http += f"bearer_token_env_var = {json.dumps(KEY_NAME)}\n"
    reporter.item("CONFIG", "codex", **http, file=CODEX_FILE, toml=codex_http)
    reporter.item(
        "CONFIG",
        "codex",
        transport="stdio",
        command=shlex.join(["codex", "mcp", "add", SERVER_NAME, "--", *stdio_command]),
    )

    cursor_http: dict[str, Any] = {"url": mcp_url}
    if has_key:
        cursor_http["headers"] = {"Authorization": f"Bearer ${{env:{KEY_NAME}}}"}
    stdio_server = {"command": stdio_command[0], "args": stdio_command[1:]}
    reporter.item("CONFIG", "cursor", **http, file=CURSOR_FILE, json=_servers(cursor_http))
    reporter.item(
        "CONFIG", "cursor", transport="stdio", file=CURSOR_FILE, json=_servers(stdio_server)
    )
    reporter.item(
        "CONFIG",
        "claude-desktop",
        transport="stdio",
        file=CLAUDE_DESKTOP_FILE,
        json=_servers(stdio_server),
    )

    api_key = f'os.environ["{KEY_NAME}"]' if has_key else '"unused"'
    python = (
        "import os; from openai import OpenAI; "
        f'client = OpenAI(base_url="{base}/v1", api_key={api_key})'
    )
    reporter.item("CONFIG", "openai-sdk", **http, base_url=f"{base}/v1", python=python)


def _servers(server: dict[str, Any]) -> str:
    return json.dumps({"mcpServers": {SERVER_NAME: server}})


def _client_host(host: str) -> str:
    """The address a local client uses: all-interfaces binds are reached via loopback."""
    if host in ("0.0.0.0", "::", "[::]", ""):
        return "127.0.0.1"
    return f"[{host}]" if ":" in host and not host.startswith("[") else host
