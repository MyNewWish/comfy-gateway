import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeGit

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pyright: ignore[reportMissingImports]


@pytest.fixture
def uv_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in `uv` first on PATH, so tests don't depend on the real one."""
    bin_dir = tmp_path / "uv-bin"
    bin_dir.mkdir()
    (bin_dir / "uv.exe").write_bytes(b"")
    (bin_dir / "uv").write_text("#!/bin/sh\n")
    (bin_dir / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.usefixtures("uv_on_path")
def test_init_creates_the_project_folder(tmp_path: Path) -> None:
    project = tmp_path / "my-gateway"

    assert main(["init", str(project)]) == ExitCode.OK

    for name in [
        ".env",
        ".env.example",
        ".gitignore",
        "pyproject.toml",
        "serve.bat",
        "serve.sh",
        ".claude/settings.json",
    ]:
        assert (project / name).is_file(), name
    assert (project / "workflows").is_dir()
    assert (project / "fixtures").is_dir()


@pytest.mark.usefixtures("uv_on_path")
def test_init_points_env_at_a_gitignored_data_folder(tmp_path: Path) -> None:
    project = tmp_path / "gw"

    main(["init", str(project)])

    env = (project / ".env").read_text()
    assert "CG_DATA_DIR=data\n" in env
    ignored = (project / ".gitignore").read_text().splitlines()
    assert "/data/" in ignored
    assert ".env" in ignored
    assert (project / "data").is_dir()


@pytest.mark.usefixtures("uv_on_path")
def test_init_accepts_a_data_folder_outside_the_project(tmp_path: Path) -> None:
    project = tmp_path / "gw"
    data = tmp_path / "big-disk" / "cg-data"

    main(["init", str(project), "--data-dir", str(data)])

    assert f"CG_DATA_DIR={data.as_posix()}\n" in (project / ".env").read_text()
    assert data.is_dir()
    assert not (project / "data").exists()


@pytest.mark.usefixtures("uv_on_path")
def test_env_example_lists_settings_and_secrets_without_values(tmp_path: Path) -> None:
    project = tmp_path / "gw"

    main(["init", str(project)])

    example = (project / ".env.example").read_text().splitlines()
    for key in ["CG_DATA_DIR", "HF_TOKEN", "CIVITAI_TOKEN", "GATEWAY_API_KEY", "COMFY_URL"]:
        assert any(line.lstrip("# ").startswith(f"{key}=") for line in example), key
    assert "HF_TOKEN=\n" in (project / ".env").read_text()


@pytest.mark.usefixtures("uv_on_path")
def test_claude_settings_deny_reading_env(tmp_path: Path) -> None:
    project = tmp_path / "gw"

    main(["init", str(project)])

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    deny = settings["permissions"]["deny"]
    # Read rules also cover Grep and Glob; Bash reads need their own argument patterns.
    assert {"Read(./.env)", "Read(**/.env)", "Read(**/.env.*)"} <= set(deny)
    for command in ("cat", "head", "tail", "less", "more", "type", "grep", "rg"):
        assert f"Bash({command} *.env*)" in deny


@pytest.mark.usefixtures("uv_on_path")
def test_pyproject_pins_the_gateway_package_at_the_running_commit(tmp_path: Path) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    project = tmp_path / "gw"

    main(["init", str(project)])

    pyproject = tomllib.loads((project / "pyproject.toml").read_text())
    assert pyproject["project"]["dependencies"] == [
        f"comfy-gateway @ git+https://github.com/MyNewWish/comfy-gateway@{head}"
    ]


@pytest.mark.usefixtures("uv_on_path")
def test_launch_scripts_start_the_server_with_uv(tmp_path: Path) -> None:
    project = tmp_path / "gw"

    main(["init", str(project)])

    assert "uv run cg serve" in (project / "serve.sh").read_text()
    assert "uv run cg serve" in (project / "serve.bat").read_text()
    assert (project / "serve.sh").read_bytes().count(b"\r\n") == 0


@pytest.mark.usefixtures("uv_on_path")
def test_init_never_overwrites_existing_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "gw"
    project.mkdir()
    (project / ".env").write_text("HF_TOKEN=keep-me\n")

    assert main(["init", str(project)]) == ExitCode.OK

    assert (project / ".env").read_text() == "HF_TOKEN=keep-me\n"
    lines = capsys.readouterr().out.splitlines()
    assert "EXISTS .env" in lines
    assert "CREATED pyproject.toml" in lines


@pytest.mark.usefixtures("uv_on_path")
def test_vendor_copies_the_package_source_into_the_project(tmp_path: Path) -> None:
    project = tmp_path / "gw"

    assert main(["init", str(project), "--vendor"]) == ExitCode.OK

    vendored = project / "vendor" / "comfy-gateway"
    assert (vendored / "src" / "comfy_gateway" / "cli.py").is_file()
    assert not list(vendored.rglob("__pycache__"))
    vendored_meta = tomllib.loads((vendored / "pyproject.toml").read_text())
    assert vendored_meta["project"]["name"] == "comfy-gateway"
    pyproject = tomllib.loads((project / "pyproject.toml").read_text())
    assert pyproject["project"]["dependencies"] == ["comfy-gateway"]
    assert pyproject["tool"]["uv"]["sources"]["comfy-gateway"] == {"path": "vendor/comfy-gateway"}


def test_missing_uv_is_reported_with_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    project = tmp_path / "gw"

    code = main(["init", str(project)])

    assert code == ExitCode.MISSING_UV
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("MISSING_UV uv install=")
    assert "astral.sh/uv/install" in line
    assert not project.exists()


@pytest.mark.usefixtures("uv_on_path")
def test_json_flag_ends_with_a_summary_of_every_item(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "my gw"

    main(["init", str(project), "--json"])

    *item_lines, last = capsys.readouterr().out.splitlines()
    summary = json.loads(last)
    assert summary["command"] == "init"
    assert summary["ok"] is True
    assert summary["exit_code"] == 0
    assert {"code": "CREATED", "subject": ".env"} in summary["items"]
    assert len(summary["items"]) == len(item_lines)
    assert item_lines[-1] == f'OK "{project.resolve().as_posix()}"'


def test_json_summary_carries_the_blocking_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    main(["init", str(tmp_path / "gw"), "--json"])

    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["ok"] is False
    assert summary["exit_code"] == ExitCode.MISSING_UV
    assert summary["items"][0]["code"] == "MISSING_UV"
    assert "astral.sh/uv/install" in summary["items"][0]["install"]


def test_each_blocking_reason_has_its_own_exit_code() -> None:
    blocking = [
        ExitCode.MISSING_UV,
        ExitCode.MISSING_SECRET,
        ExitCode.NEEDS_APPROVAL,
        ExitCode.VALIDATION_FAILED,
        ExitCode.COMFY_DOWN,
    ]
    codes = {int(code) for code in blocking}
    assert len(codes) == len(blocking)
    assert codes.isdisjoint({0, 1, 2})


COMMIT = "1234567890abcdef1234567890abcdef12345678"
PIN = f"comfy-gateway @ git+https://github.com/MyNewWish/comfy-gateway@{COMMIT}"


def pinned(project: Path) -> list[str]:
    return tomllib.loads((project / "pyproject.toml").read_text())["project"]["dependencies"]


@pytest.mark.usefixtures("uv_on_path")
def test_pushed_clean_commit_is_pinned_without_warning(
    tmp_path: Path, fake_git: FakeGit, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(COMMIT, remote_branches=["origin/main"])
    project = tmp_path / "gw"

    assert main(["init", str(project)]) == ExitCode.OK

    assert pinned(project) == [PIN]
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN")]


@pytest.mark.usefixtures("uv_on_path")
def test_unpushed_commit_is_pinned_with_a_warning(
    tmp_path: Path, fake_git: FakeGit, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(COMMIT, remote_branches=[])
    project = tmp_path / "gw"

    assert main(["init", str(project), "--json"]) == ExitCode.OK

    assert pinned(project) == [PIN]
    out = capsys.readouterr().out.splitlines()
    assert f'WARN pin commit={COMMIT} reason="not pushed to any remote branch"' in out
    assert json.loads(out[-1])["ok"] is True


@pytest.mark.usefixtures("uv_on_path")
def test_uncommitted_changes_are_warned_about(
    tmp_path: Path, fake_git: FakeGit, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(COMMIT, dirty=True, remote_branches=["origin/main"])

    main(["init", str(tmp_path / "gw")])

    out = capsys.readouterr().out.splitlines()
    assert (
        f'WARN pin commit={COMMIT} reason="uncommitted changes are not in the pinned commit"' in out
    )


@pytest.mark.usefixtures("uv_on_path")
def test_vendored_project_has_no_pin_warning(
    tmp_path: Path, fake_git: FakeGit, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_git.set_checkout(COMMIT, dirty=True, remote_branches=[])

    main(["init", str(tmp_path / "gw"), "--vendor"])

    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN")]
