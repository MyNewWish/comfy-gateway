"""`cg restart`: Manager reboot first, kill + relaunch otherwise, never over a queued prompt."""

import json
import uuid
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def reboots(fake: FakeComfy) -> list[str]:
    return [r["path"] for r in fake.requests() if r["path"].endswith("/manager/reboot")]


def test_restart_uses_the_manager_reboot_when_comfyui_has_one(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    before = fake_comfy.pid

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert reboots(fake_comfy)
    assert fake_comfy.pid != before
    assert fake_comfy.is_up()
    assert lines(out, "RESTARTED") and "method=manager" in lines(out, "RESTARTED")[0]


def test_without_a_manager_comfyui_is_stopped_and_relaunched_with_its_console_captured(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.configure(manager=False)
    before = fake_comfy.pid

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "method=relaunch" in lines(out, "RESTARTED")[0]
    assert fake_comfy.pid != before
    assert fake_comfy.is_up()
    console = project / "data" / "logs" / "comfyui.log"
    assert "To see the GUI go to" in console.read_text()


def test_restart_is_refused_while_a_prompt_is_queued_unless_forced(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.configure(paused=True)
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    ComfyClient(fake_comfy.url).submit(graph, client_id="someone-else", prompt_id=str(uuid.uuid4()))
    before = fake_comfy.pid

    refused = main(["restart"])

    out = capsys.readouterr().out
    assert refused == ExitCode.COMFY_BUSY, out
    [busy] = lines(out, "BUSY")
    assert "running=0 pending=1" in busy
    assert "--force" in busy
    assert not reboots(fake_comfy)
    assert fake_comfy.pid == before

    forced = main(["restart", "--force"])

    out = capsys.readouterr().out
    assert forced == ExitCode.OK, out
    assert fake_comfy.pid != before


def test_a_comfyui_that_holds_its_connection_counts_as_busy(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.configure(stall=True)

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.COMFY_BUSY, out
    assert not reboots(fake_comfy)


def test_a_comfyui_that_is_down_is_launched(
    project_dir: Path,
    fake_comfy_launcher: FakeComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "method=launch" in lines(out, "RESTARTED")[0]
    assert fake_comfy_launcher.is_up()


def test_a_remote_comfyui_is_not_restarted(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.setenv("COMFY_URL", "http://192.0.2.10:8188")

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "REMOTE")[0].startswith("REMOTE http://192.0.2.10:8188 disabled=restart")


def test_without_a_manager_or_a_launcher_comfyui_is_left_running(
    project: Path,
    fake_comfy: FakeComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = project / ".env"
    kept = [line for line in env.read_text().splitlines() if not line.startswith("COMFY_LAUNCHER")]
    env.write_text("\n".join(kept) + "\n")
    monkeypatch.delenv("COMFY_LAUNCHER", raising=False)
    fake_comfy.configure(manager=False)
    before = fake_comfy.pid

    code = main(["restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "NO_LAUNCHER")
    assert fake_comfy.is_up()
    assert fake_comfy.pid == before
