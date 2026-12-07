"""`cg serve --print-config`: client configuration snippets for MCP clients and the OpenAI SDK."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pyright: ignore[reportMissingImports]


def snippets(project: Path, capsys: pytest.CaptureFixture[str], *args: str) -> list[dict[str, str]]:
    code = main(["serve", "--project", str(project), "--print-config", "--json", *args])
    assert code == ExitCode.OK
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    return [item for item in summary["items"] if item["code"] == "CONFIG"]


def find(items: list[dict[str, str]], client: str, transport: str) -> dict[str, str]:
    [item] = [i for i in items if i["subject"] == client and i.get("transport") == transport]
    return item


def test_prints_http_and_stdio_snippets_without_comfyui(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / ".env").write_text("CG_DATA_DIR=data\n")  # no COMFY_URL: nothing is started

    items = snippets(project, capsys)

    claude_http = find(items, "claude-code", "http")
    assert shlex.split(claude_http["command"]) == [
        "claude",
        "mcp",
        "add",
        "--transport",
        "http",
        "comfy-gateway",
        "http://127.0.0.1:8100/mcp",
    ]
    claude_stdio = shlex.split(find(items, "claude-code", "stdio")["command"])
    assert claude_stdio[:5] == ["claude", "mcp", "add", "comfy-gateway", "--"]
    assert claude_stdio[5:] == [
        "uv",
        "run",
        "--directory",
        project.resolve().as_posix(),
        "cg",
        "mcp",
        "--stdio",
    ]

    cursor_http = find(items, "cursor", "http")
    assert cursor_http["file"] == ".cursor/mcp.json"
    assert json.loads(cursor_http["json"]) == {
        "mcpServers": {"comfy-gateway": {"url": "http://127.0.0.1:8100/mcp"}}
    }
    cursor_stdio = json.loads(find(items, "cursor", "stdio")["json"])
    server = cursor_stdio["mcpServers"]["comfy-gateway"]
    assert [server["command"], *server["args"]] == claude_stdio[5:]

    desktop = json.loads(find(items, "claude-desktop", "stdio")["json"])
    assert desktop == cursor_stdio

    openai = find(items, "openai-sdk", "http")
    assert openai["base_url"] == "http://127.0.0.1:8100/v1"
    assert 'base_url="http://127.0.0.1:8100/v1"' in openai["python"]


def test_codex_gets_a_mcp_add_command_and_a_config_toml_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / ".env").write_text("CG_DATA_DIR=data\n")

    items = snippets(project, capsys)

    codex_stdio = shlex.split(find(items, "codex", "stdio")["command"])
    assert codex_stdio == [
        "codex",
        "mcp",
        "add",
        "comfy-gateway",
        "--",
        "uv",
        "run",
        "--directory",
        project.resolve().as_posix(),
        "cg",
        "mcp",
        "--stdio",
    ]
    codex_http = find(items, "codex", "http")
    assert codex_http["file"] == "~/.codex/config.toml"
    assert tomllib.loads(codex_http["toml"]) == {
        "mcp_servers": {"comfy-gateway": {"url": "http://127.0.0.1:8100/mcp"}}
    }


def test_uses_the_configured_and_given_address(
    project_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (project_dir / ".env").open("a") as env:
        env.write("CG_PORT=9100\n")

    items = snippets(project_dir, capsys)
    assert find(items, "openai-sdk", "http")["base_url"] == "http://127.0.0.1:9100/v1"

    items = snippets(project_dir, capsys, "--port", "9200")
    assert "http://127.0.0.1:9200/mcp" in find(items, "claude-code", "http")["command"]


def test_with_a_key_snippets_send_it_by_reference_and_never_print_it(
    project_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (project_dir / ".env").open("a") as env:
        env.write("GATEWAY_API_KEY=s3cret-value\nCG_HOST=0.0.0.0\n")

    code = main(["serve", "--project", str(project_dir), "--print-config"])
    out = capsys.readouterr().out
    assert code == ExitCode.OK
    assert "s3cret-value" not in out

    items = snippets(project_dir, capsys)
    claude_http = shlex.split(find(items, "claude-code", "http")["command"])
    assert claude_http[-2:] == ["--header", "Authorization: Bearer ${GATEWAY_API_KEY}"]
    # An all-interfaces bind is reached locally through the loopback address.
    assert "http://127.0.0.1:8100/mcp" in claude_http
    cursor = json.loads(find(items, "cursor", "http")["json"])
    assert cursor["mcpServers"]["comfy-gateway"]["headers"] == {
        "Authorization": "Bearer ${env:GATEWAY_API_KEY}"
    }
    assert 'os.environ["GATEWAY_API_KEY"]' in find(items, "openai-sdk", "http")["python"]
    codex = tomllib.loads(find(items, "codex", "http")["toml"])
    assert codex["mcp_servers"]["comfy-gateway"]["bearer_token_env_var"] == "GATEWAY_API_KEY"
    assert all(item["auth"] == "on" for item in items if item["transport"] == "http")


def test_a_non_local_bind_without_a_key_is_refused_as_for_serving(
    project_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["serve", "--project", str(project_dir), "--print-config", "--host", "0.0.0.0"])

    assert code == ExitCode.MISSING_SECRET
    assert capsys.readouterr().out.startswith("REFUSED 0.0.0.0")
