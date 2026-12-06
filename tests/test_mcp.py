"""The MCP server, through the official MCP client against the fake ComfyUI.

Streamable HTTP is reached in-process through an ASGI transport on the same app
as the OpenAI API (`/mcp`); the Gateway behind it is started the way `cg serve`
starts it. stdio gets one smoke test against a real `cg mcp --stdio` process.
"""

from __future__ import annotations

import base64
import os
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx2 as httpx
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.jobs import probe
from comfy_gateway.output import ExitCode
from comfy_gateway.server import Gateway, create_app
from fakes.plugin import FakeComfy
from test_server import add_caption_workflow, append_env
from test_validate_cli import add_workflow, read_mapping, write_mapping

BASE = "http://127.0.0.1:8100"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy) -> Path:
    add_workflow(project_dir, "txt2img")
    add_workflow(project_dir, "edit", "edit_two_refs")
    add_caption_workflow(project_dir)
    folder = project_dir / "workflows" / "txt2img"
    data = read_mapping(folder)
    data["prompt_guide"] = "Describe the scene in one sentence; name the style last."
    write_mapping(folder, data)
    return project_dir


def start_gateway(project: Path) -> Gateway:
    gateway = Gateway(Config.load(project))
    gateway.start()
    assert gateway.wait_ready(30)
    return gateway


@pytest.fixture
def gateway(project: Path) -> Iterator[Gateway]:
    gateway = start_gateway(project)
    try:
        yield gateway
    finally:
        gateway.close()


@asynccontextmanager
async def connect(gateway: Gateway, api_key: str | None = None) -> AsyncIterator[Client]:
    """An MCP client session over streamable HTTP to the app's `/mcp`.

    Entered inside each test (not a fixture): its task groups must close in the
    task that opened them.
    """
    app = create_app(gateway)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=BASE, headers=headers, timeout=60
        ) as http,
        Client(streamable_http_client(f"{BASE}/mcp", http_client=http)) as client,
    ):
        yield client


def structured(result: Any) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


def text_of(result: Any) -> str:
    return " ".join(c.text for c in result.content if c.type == "text")


def file_bytes(output: dict[str, Any]) -> bytes:
    """The file a result's output names by its local path."""
    return Path(output["path"]).read_bytes()


async def test_list_workflows_over_streamable_http(gateway: Gateway) -> None:
    async with connect(gateway) as mcp:
        tools = {t.name for t in (await mcp.list_tools()).tools}
        listed = structured(await mcp.call_tool("list_workflows", {}))

    assert tools == {"list_workflows", "describe_workflow", "run_workflow", "get_job", "cancel_job"}
    assert {w["id"]: w["kind"] for w in listed["workflows"]} == {
        "txt2img": "image",
        "edit": "image_edit",
        "caption": "text",
    }


def skip_test(project: Path, monkeypatch: pytest.MonkeyPatch, workflow: str) -> None:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project))
    assert main(["test", workflow, "--level", "skip"]) == ExitCode.OK


async def test_list_workflows_marks_untested_workflows_and_still_serves_them(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_test(project, monkeypatch, "edit")
    gateway = start_gateway(project)
    try:
        async with connect(gateway) as mcp:
            listed = structured(await mcp.call_tool("list_workflows", {}))
            described = structured(await mcp.call_tool("describe_workflow", {"workflow": "edit"}))
    finally:
        gateway.close()

    # Only the skipped one: no recorded test state (set up before it existed) is unknown.
    assert {w["id"]: w["untested"] for w in listed["workflows"]} == {
        "txt2img": False,
        "edit": True,
        "caption": False,
    }
    assert described["untested"] is True


async def test_per_workflow_tools_say_when_a_workflow_is_untested(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_test(project, monkeypatch, "edit")
    append_env(project, MCP_TOOLS="per_workflow")
    gateway = start_gateway(project)
    try:
        async with connect(gateway) as mcp:
            tools = {t.name: t for t in (await mcp.list_tools()).tools}
    finally:
        gateway.close()

    assert "untested" in (tools["edit"].description or "")
    assert "untested" not in (tools["txt2img"].description or "")


async def test_describe_then_run_returns_path_and_url_without_inline_image(
    gateway: Gateway,
) -> None:
    async with connect(gateway) as mcp:
        described = structured(await mcp.call_tool("describe_workflow", {"workflow": "txt2img"}))
        result = await mcp.call_tool(
            "run_workflow",
            {"workflow": "txt2img", "params": {"prompt": "a cat", "width": 64, "height": 48}},
        )

    assert described["prompt_guide"].startswith("Describe the scene")
    assert described["params"]["properties"]["prompt"]["type"] == "string"
    assert described["params"]["properties"]["width"]["type"] == "integer"
    assert [o["type"] for o in described["outputs"]] == ["image"]
    job = structured(result)
    assert job["status"] == "success"
    [output] = job["outputs"]
    assert probe(file_bytes(output)).width == 64
    assert output["url"].startswith(f"{BASE}/files/")
    assert all(c.type == "text" for c in result.content)


async def test_return_image_inlines_the_image(gateway: Gateway) -> None:
    async with connect(gateway) as mcp:
        result = await mcp.call_tool(
            "run_workflow",
            {"workflow": "txt2img", "params": {"prompt": "a cat"}, "return_image": True},
        )

    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1
    assert images[0].mime_type == "image/png"
    assert base64.b64decode(images[0].data).startswith(b"\x89PNG")


async def test_the_result_url_is_served_by_the_same_app(gateway: Gateway) -> None:
    app = create_app(gateway)
    async with connect(gateway) as mcp:
        job = structured(
            await mcp.call_tool("run_workflow", {"workflow": "txt2img", "params": {"prompt": "x"}})
        )
    output = job["outputs"][0]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as http:
        response = await http.get(output["url"])

    assert response.status_code == 200
    assert response.content == file_bytes(output)


async def test_prompt_guides_are_mcp_prompts(gateway: Gateway) -> None:
    async with connect(gateway) as mcp:
        prompts = [p.name for p in (await mcp.list_prompts()).prompts]
        guide = await mcp.get_prompt("txt2img", {"request": "a lighthouse at dusk"})

    assert prompts == ["txt2img"]
    [message] = guide.messages
    assert message.content.type == "text"
    assert "name the style last" in message.content.text
    assert "a lighthouse at dusk" in message.content.text


async def test_a_long_job_returns_a_job_id_after_wait_s_and_completes_via_get_job(
    gateway: Gateway, fake_comfy: FakeComfy
) -> None:
    fake_comfy.configure(exec_delay=0.4)
    async with connect(gateway) as mcp:
        started = time.monotonic()
        pending = structured(
            await mcp.call_tool(
                "run_workflow",
                {"workflow": "txt2img", "params": {"prompt": "slow"}, "wait_s": 0.5},
            )
        )
        returned_after = time.monotonic() - started
        polls: list[dict[str, Any]] = []
        deadline = time.monotonic() + 30
        while not polls or polls[-1]["status"] not in ("success", "error", "cancelled"):
            assert time.monotonic() < deadline, polls[-1]
            polls.append(structured(await mcp.call_tool("get_job", {"job_id": pending["job_id"]})))
            await anyio.sleep(0.3)

    assert set(pending) >= {"job_id", "status", "progress"}
    assert pending["status"] in ("queued", "running")
    assert "outputs" not in pending
    assert returned_after < 2.5
    assert len(polls) > 1
    assert polls[-1]["status"] == "success"
    assert file_bytes(polls[-1]["outputs"][0])


async def test_run_workflow_notifies_progress_while_it_waits(
    gateway: Gateway, fake_comfy: FakeComfy
) -> None:
    fake_comfy.configure(exec_delay=0.2)
    seen: list[tuple[float, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        seen.append((progress, message))

    async with connect(gateway) as mcp:
        result = await mcp.call_tool(
            "run_workflow",
            {"workflow": "txt2img", "params": {"prompt": "steps", "steps": 3}},
            progress_callback=on_progress,
        )

    job = structured(result)
    assert job["status"] == "success"
    assert len(seen) == 3
    assert [p for p, _ in seen] == sorted({p for p, _ in seen})
    assert all(m and job["job_id"] in m for _, m in seen)


async def test_cancel_job_cancels_a_running_job(gateway: Gateway, fake_comfy: FakeComfy) -> None:
    fake_comfy.configure(exec_delay=1.0)
    async with connect(gateway) as mcp:
        pending = structured(
            await mcp.call_tool(
                "run_workflow", {"workflow": "txt2img", "params": {"prompt": "x"}, "wait_s": 0}
            )
        )
        cancelled = structured(await mcp.call_tool("cancel_job", {"job_id": pending["job_id"]}))

    assert cancelled["job_id"] == pending["job_id"]
    assert cancelled["cancelled"] is True


async def test_per_workflow_mode_exposes_typed_tools_from_mappings(project: Path) -> None:
    append_env(project, MCP_TOOLS="per_workflow")
    gateway = start_gateway(project)
    try:
        async with connect(gateway) as mcp:
            tools = {t.name: t for t in (await mcp.list_tools()).tools}
            result = await mcp.call_tool("txt2img", {"prompt": "a fox", "width": 80})
    finally:
        gateway.close()

    assert set(tools) == {"txt2img", "edit", "caption", "get_job", "cancel_job"}
    schema = tools["txt2img"].input_schema
    assert schema["properties"]["prompt"]["type"] == "string"
    assert schema["properties"]["width"]["type"] == "integer"
    assert (
        schema["properties"]["width"]["default"]
        == read_mapping(project / "workflows" / "txt2img")["params"]["width"]["default"]
    )
    assert schema["properties"]["wait_s"]["type"] == "number"
    assert "name the style last" in (tools["txt2img"].description or "")
    edit = tools["edit"].input_schema["properties"]
    assert edit["image_1"]["type"] == "string"
    assert "URL" in edit["image_1"]["description"]
    job = structured(result)
    assert job["status"] == "success"
    assert probe(file_bytes(job["outputs"][0])).width == 80


async def test_with_a_key_mcp_needs_the_bearer_key(project: Path) -> None:
    append_env(project, GATEWAY_API_KEY="s3cret-key")
    gateway = start_gateway(project)
    app = create_app(gateway)
    try:
        async with connect(gateway, api_key="s3cret-key") as mcp:
            listed = structured(await mcp.call_tool("list_workflows", {}))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as http,
        ):
            anonymous = await http.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Accept": "application/json, text/event-stream"},
            )
    finally:
        gateway.close()

    assert listed["workflows"]
    assert anonymous.status_code == 401


async def test_without_a_key_mcp_refuses_a_non_loopback_host(gateway: Gateway) -> None:
    app = create_app(gateway)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://evil.example"
        ) as http,
    ):
        response = await http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Accept": "application/json, text/event-stream"},
        )

    assert response.status_code == 421


async def test_stdio_smoke(project: Path) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "import sys; from comfy_gateway.cli import main; sys.exit(main())",
            "mcp",
            "--stdio",
            "--project",
            str(project),
        ],
        env=dict(os.environ),
    )
    async with Client(server) as mcp:
        tools = {t.name for t in (await mcp.list_tools()).tools}
        result = await mcp.call_tool(
            "run_workflow", {"workflow": "txt2img", "params": {"prompt": "over stdio"}}
        )

    assert "run_workflow" in tools
    job = structured(result)
    assert job["status"] == "success"
    assert file_bytes(job["outputs"][0])
    assert job["outputs"][0]["url"].startswith("http://127.0.0.1:8100/files/")


async def test_bad_requests_are_tool_errors(gateway: Gateway) -> None:
    async with connect(gateway) as mcp:
        unknown = await mcp.call_tool("run_workflow", {"workflow": "nope"})
        bad_param = await mcp.call_tool(
            "run_workflow", {"workflow": "txt2img", "params": {"colour": "red"}}
        )
        no_job = await mcp.call_tool("get_job", {"job_id": "20990101-000000-abcdef"})

    assert unknown.is_error
    assert "no Workflow nope" in text_of(unknown)
    assert bad_param.is_error
    assert "colour" in text_of(bad_param)
    assert no_job.is_error
