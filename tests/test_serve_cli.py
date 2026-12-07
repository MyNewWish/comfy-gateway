"""`cg serve`: bind rules, autostart of ComfyUI and logs, with a real server process."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from openai import OpenAI

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from comfy_gateway.server.serve_cmd import LOG_MAX_BYTES
from fakes.plugin import FakeComfy, free_port
from test_validate_cli import add_workflow


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])
def test_a_non_local_bind_without_a_key_refuses_to_start(
    project_dir: Path, host: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["serve", "--project", str(project_dir), "--host", host])

    assert code == ExitCode.MISSING_SECRET
    out = capsys.readouterr().out
    assert out.startswith("REFUSED ")
    assert "GATEWAY_API_KEY" in out


def test_a_non_local_bind_from_env_without_a_key_refuses_to_start(
    project_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (project_dir / ".env").open("a") as env:
        env.write("CG_HOST=0.0.0.0\n")

    code = main(["serve", "--project", str(project_dir)])

    assert code == ExitCode.MISSING_SECRET
    assert "REFUSED 0.0.0.0" in capsys.readouterr().out


def test_without_comfy_url_serve_reports_comfy_down(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / ".env").write_text("CG_DATA_DIR=data\n")

    assert main(["serve", "--project", str(project)]) == ExitCode.COMFY_DOWN
    assert capsys.readouterr().out.startswith("COMFY_DOWN ")


@pytest.fixture
def serve_process(
    project_dir: Path, fake_comfy_launcher: FakeComfy
) -> Iterator[tuple[str, subprocess.Popen[str]]]:
    """`cg serve` running as its own process; ComfyUI is not running when it starts."""
    add_workflow(project_dir, "txt2img")
    logs = project_dir / "data" / "logs"
    logs.mkdir(parents=True)
    (logs / "gateway.log").write_bytes(b"old line\n" * (LOG_MAX_BYTES // 9 + 1))
    port = free_port()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from comfy_gateway.cli import main; sys.exit(main())",
            "serve",
            "--project",
            str(project_dir),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        yield f"http://127.0.0.1:{port}", process
    finally:
        process.terminate()
        process.wait(timeout=20)
        if process.stdout:
            process.stdout.close()


@pytest.fixture
def server(serve_process: tuple[str, subprocess.Popen[str]]) -> str:
    return serve_process[0]


def test_serve_prints_the_test_page_url_after_serving(
    serve_process: tuple[str, subprocess.Popen[str]],
) -> None:
    url, process = serve_process
    assert process.stdout is not None
    lines: list[str] = []
    while not any(line.startswith("UI ") for line in lines):
        line = process.stdout.readline()
        assert line, f"cg serve ended without a UI line: {lines}"
        lines.append(line.strip())
    items = [line for line in lines if line.split(" ", 1)[0] in ("SERVING", "UI")]

    assert items == [f"SERVING {url} auth=off", f"UI {url}/ui"]


def test_serve_starts_comfyui_and_logs_the_gateway_jobs_and_comfyui_console(
    server: str, project_dir: Path, fake_comfy_launcher: FakeComfy
) -> None:
    client = OpenAI(api_key="unused", base_url=f"{server}/v1", max_retries=0, timeout=30)
    deadline = time.monotonic() + 60
    models: list[str] = []
    while time.monotonic() < deadline:
        try:
            models = [m.id for m in client.models.list()]
            break
        except Exception:  # connection refused while starting, then 503
            time.sleep(0.25)
    assert models == ["txt2img"]

    image = client.images.generate(model="txt2img", prompt="a cat", size="64x64")

    assert (image.data or [])[0].url
    assert fake_comfy_launcher.pid is not None
    logs = project_dir / "data" / "logs"
    assert "To see the GUI go to" in (logs / "comfyui.log").read_text()
    gateway_log = (logs / "gateway.log").read_text()
    assert "starting ComfyUI" in gateway_log
    assert "Workflow txt2img loaded" in gateway_log
    assert "submitted workflow=txt2img" in gateway_log
    assert list((project_dir / "data" / "outputs").glob("*/*/job.log"))
    # The full log was rotated away when the server started writing.
    assert (logs / "gateway.log.1").read_bytes().startswith(b"old line")
    assert "old line" not in gateway_log
