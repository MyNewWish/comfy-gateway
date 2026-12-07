"""`cg version` and `cg update`: the skills check the Project's gateway, and move its pin."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from comfy_gateway.version_cmd import SKILL_API
from fakes.plugin import FakeGit, write_script

REPO_URL = "https://github.com/MyNewWish/comfy-gateway"
OLD = "1" * 40
NEW = "2" * 40

FAKE_UV = """\
import json, sys
from pathlib import Path
state = Path(sys.argv[1])
data = json.loads(state.read_text())
data["calls"].append(sys.argv[2:])
state.write_text(json.dumps(data))
if data["fail"]:
    print("error: Failed to fetch", file=sys.stderr)
    sys.exit(2)
"""


class FakeUv:
    def __init__(self, state: Path) -> None:
        self.state = state
        state.write_text(json.dumps({"calls": [], "fail": False}))

    @property
    def calls(self) -> list[list[str]]:
        return json.loads(self.state.read_text())["calls"]

    def fail(self) -> None:
        self.state.write_text(json.dumps({"calls": [], "fail": True}))


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    bin_dir = tmp_path / "fake-uv-bin"
    bin_dir.mkdir()
    script = bin_dir / "fake_uv.py"
    script.write_text(FAKE_UV)
    state = bin_dir / "uv.json"
    write_script(
        bin_dir / "uv",
        posix=f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{state}" "$@"\n',
        windows=f'@echo off\r\n"{sys.executable}" "{script}" "{state}" %*\r\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return FakeUv(state)


def make_project(tmp_path: Path, dependency: str, extra: str = "") -> Path:
    project = tmp_path / "gw"
    project.mkdir()
    (project / ".env").write_text("CG_DATA_DIR=data\n")
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "gw"\nversion = "0.1.0"\ndependencies = ["{dependency}"]\n{extra}'
    )
    return project


def items(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_version_reports_the_skill_api(
    fake_git: FakeGit, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(NEW, remote_branches=["origin/main"])

    assert main(["version"]) == ExitCode.OK

    [line] = items(capsys)
    assert line.startswith("VERSION comfy-gateway version=")
    assert f"commit={NEW}" in line
    assert line.endswith(f"skill_api={SKILL_API}")


def test_update_moves_an_old_pin_to_the_running_commit(
    tmp_path: Path, fake_git: FakeGit, fake_uv: FakeUv, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(NEW, remote_branches=["origin/main"])
    project = make_project(tmp_path, f"comfy-gateway @ git+{REPO_URL}@{OLD}")

    assert main(["update", "--project", str(project)]) == ExitCode.OK

    assert fake_uv.calls == [
        ["add", "--project", str(project.resolve()), f"comfy-gateway @ git+{REPO_URL}@{NEW}"]
    ]
    assert items(capsys)[-1] == f"UPDATED comfy-gateway from={OLD} to={NEW}"


def test_update_leaves_a_current_pin_alone(
    tmp_path: Path, fake_git: FakeGit, fake_uv: FakeUv, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(NEW, remote_branches=["origin/main"])
    project = make_project(tmp_path, f"comfy-gateway @ git+{REPO_URL}@{NEW}")

    assert main(["update", "--project", str(project)]) == ExitCode.OK

    assert fake_uv.calls == []
    assert items(capsys)[-1] == f"UP_TO_DATE comfy-gateway pin={NEW}"


def test_update_refuses_a_vendored_project(
    tmp_path: Path, fake_uv: FakeUv, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = '\n[tool.uv.sources]\ncomfy-gateway = { path = "vendor/comfy-gateway" }\n'
    project = make_project(tmp_path, "comfy-gateway", sources)

    assert main(["update", "--project", str(project)]) == ExitCode.ERROR

    assert fake_uv.calls == []
    assert items(capsys)[-1].startswith("VENDORED comfy-gateway detail=")


def test_update_relays_a_failed_uv_add(
    tmp_path: Path, fake_git: FakeGit, fake_uv: FakeUv, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(NEW, remote_branches=["origin/main"])
    fake_uv.fail()
    project = make_project(tmp_path, f"comfy-gateway @ git+{REPO_URL}@{OLD}")

    assert main(["update", "--project", str(project)]) == ExitCode.ERROR

    assert items(capsys)[-1] == 'UPDATE_FAILED comfy-gateway detail="error: Failed to fetch"'
