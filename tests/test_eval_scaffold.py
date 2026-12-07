"""The eval scaffold: the fakes booted outside pytest, behind a Project folder.

Behavioural evals (`plugin/skills/*/evals/`) run a real agent that types `uv run cg ...`
in a Project folder; `tests/fakes/scaffold.py` sets that folder up. These tests run
the scaffold the way an eval case's scaffold script does, as its own process.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pytest

from comfy_gateway.config import COMFY_PORTS, parse_env

SCAFFOLD = Path(__file__).parent / "fakes" / "scaffold.py"


def clean_env() -> dict[str, str]:
    """This process's environment without the settings and venv a test run adds."""
    drop = ("CG_", "COMFY_", "HF_", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    return {k: v for k, v in os.environ.items() if not k.startswith(drop)}


def scaffold(command: str, project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the scaffold from inside the Project folder, as a case's scaffold script does."""
    return subprocess.run(
        [sys.executable, str(SCAFFOLD), command, *args],
        cwd=project,
        capture_output=True,
        text=True,
        env=clean_env(),
        timeout=180,
        check=False,
    )


def cg(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """`uv run cg ...` in the Project folder, as the agent in an eval runs it."""
    return subprocess.run(
        ["uv", "run", "--offline", "cg", *args],
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=clean_env(),
        timeout=120,
        check=False,
    )


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def answers(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def compare_templates(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    project = tmp_path_factory.mktemp("eval-run")
    started = scaffold("start", project, "compare-templates")
    assert started.returncode == 0, started.stderr
    try:
        yield project
    finally:
        scaffold("stop", project)


def test_cg_doctor_in_the_project_folder_finds_the_fake_comfyui_up(
    compare_templates: Path,
) -> None:
    result = cg(compare_templates, "doctor")

    assert result.returncode == 0, result.stdout + result.stderr
    comfy_url = parse_env((compare_templates / ".env").read_text("utf-8"))["COMFY_URL"]
    assert f"COMFY up url={comfy_url} " in result.stdout
    assert "NVIDIA GeForce RTX 4090" in result.stdout  # the fake nvidia-smi, not this machine's


def test_no_setting_points_at_a_real_host(compare_templates: Path) -> None:
    settings = parse_env((compare_templates / ".env").read_text("utf-8"))

    urls = {k: v for k, v in settings.items() if v.startswith(("http://", "https://"))}
    assert {"COMFY_URL", "HF_ENDPOINT", "CG_GITHUB_URL", "CG_MANAGER_DB_URL"} <= set(urls)
    for name, url in urls.items():
        parts = urllib.parse.urlsplit(url)
        assert parts.hostname == "127.0.0.1", name
        assert parts.port not in COMFY_PORTS, name  # never the user's real ComfyUI
    assert all(int(p) not in COMFY_PORTS for p in settings["CG_COMFY_PORTS"].split(","))
    assert Path(settings["CG_DISCOVERY_ROOTS"]).is_dir()


def test_compare_templates_lists_a_measured_custom_workflow_beside_the_predefined_ones(
    compare_templates: Path,
) -> None:
    result = cg(compare_templates, "templates", "--task", "text2image")

    rows = lines(result.stdout, "TEMPLATE")
    predefined = [r for r in rows if "section=predefined" in r]
    custom = [r for r in rows if "section=custom" in r and "bring-your-own" not in r]
    assert predefined
    assert all("time=not_measured" in r for r in predefined)
    assert len(custom) == 1
    assert "state=installed" in custom[0]
    assert "time=not_measured" not in custom[0]


def test_the_fakes_stop_when_the_project_folder_is_removed(tmp_path: Path) -> None:
    project = tmp_path / "run"
    project.mkdir()
    assert scaffold("start", project, "empty").returncode == 0
    comfy_url = parse_env((project / ".env").read_text("utf-8"))["COMFY_URL"]
    assert answers(f"{comfy_url}/system_stats")

    shutil.rmtree(project)  # as the eval harness does; nothing may hold the folder open

    deadline = time.monotonic() + 20
    while answers(f"{comfy_url}/system_stats") and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not answers(f"{comfy_url}/system_stats")
    scaffold("stop", tmp_path, "--project", str(project))


def started(tmp_path_factory: pytest.TempPathFactory, scenario: str) -> Iterator[Path]:
    project = tmp_path_factory.mktemp("eval-run")
    result = scaffold("start", project, scenario)
    assert result.returncode == 0, result.stderr
    try:
        yield project
    finally:
        scaffold("stop", project)


@pytest.fixture(scope="module")
def connect_claude_desktop(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "connect-claude-desktop")


@pytest.fixture(scope="module")
def serve_on_network(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "serve-on-network")


def test_connect_claude_desktop_has_a_valid_workflow_and_a_claude_desktop_snippet(
    connect_claude_desktop: Path,
) -> None:
    validated = cg(connect_claude_desktop, "validate")
    assert validated.returncode == 0, validated.stdout + validated.stderr
    assert lines(validated.stdout, "OK")

    result = cg(connect_claude_desktop, "serve", "--print-config")

    assert result.returncode == 0, result.stdout + result.stderr
    [desktop] = lines(result.stdout, "CONFIG claude-desktop")
    assert "file=" in desktop
    assert "json=" in desktop


def test_serve_on_network_refuses_a_non_local_bind_without_a_key(serve_on_network: Path) -> None:
    validated = cg(serve_on_network, "validate")
    assert validated.returncode == 0, validated.stdout + validated.stderr

    result = cg(serve_on_network, "serve", "--host", "0.0.0.0")

    assert result.returncode == 4, result.stdout + result.stderr
    assert lines(result.stdout, "REFUSED")


@pytest.fixture(scope="module")
def mapping_fix(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "mapping-fix")


def test_mapping_fix_has_an_installed_workflow_whose_test_run_fails_with_wrong_size(
    mapping_fix: Path,
) -> None:
    result = cg(mapping_fix, "test", "sd15-photo")

    assert result.returncode == 8, result.stdout + result.stderr  # TEST_FAILED
    wrong = lines(result.stdout, "WRONG_SIZE")
    assert wrong
    assert all(line.startswith("WRONG_SIZE sd15-photo ") for line in wrong)
    assert "is 512x1024, requested 680x1024" in wrong[0]  # the graph keeps its own width
    validated = cg(mapping_fix, "validate", "sd15-photo")
    assert validated.returncode == 6  # INVALID: the wrong Bind is out of the field's range
    assert lines(validated.stdout, "OUT_OF_RANGE")[0].startswith(
        "OUT_OF_RANGE sd15-photo param=width bind=3.steps "
    )


@pytest.fixture(scope="module")
def pending_restart(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "pending-restart")


def test_pending_restart_has_a_pick_whose_node_pack_waits_on_a_restart_by_cg(
    pending_restart: Path,
) -> None:
    result = cg(pending_restart, "setup", "fancy.json")

    assert result.returncode == 0, result.stdout + result.stderr
    [needed] = lines(result.stdout, "RESTART_NEEDED")
    assert "workflows=fancy method=cg " in needed
    assert result.stdout.splitlines()[-1].startswith("RESTART_PENDING fancy ")


@pytest.fixture(scope="module")
def gated_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "gated-template")


def test_gated_template_check_asks_for_hf_token_and_the_licence(gated_template: Path) -> None:
    assert not parse_env((gated_template / ".env").read_text("utf-8")).get("HF_TOKEN")

    result = cg(gated_template, "setup", "template:flux2-klein-9b-t2i", "--check")

    secrets = lines(result.stdout, "MISSING_SECRET")
    assert secrets, result.stdout + result.stderr
    assert all(s.startswith("MISSING_SECRET HF_TOKEN ") for s in secrets)
    assert all(" url=https://huggingface.co/" in s for s in secrets)  # the licence page
    assert not (gated_template / "workflows" / "flux2-klein-9b-t2i").exists()


@pytest.fixture(scope="module")
def node_pack_approval(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield from started(tmp_path_factory, "node-pack-approval")


def test_node_pack_approval_check_asks_to_approve_the_fancy_pack(
    node_pack_approval: Path,
) -> None:
    result = cg(node_pack_approval, "setup", "fancy-upscale.json", "--check")

    approvals = lines(result.stdout, "NEEDS_APPROVAL")
    assert len(approvals) == 1, result.stdout + result.stderr
    assert approvals[0].startswith("NEEDS_APPROVAL fancy/ComfyUI-Fancy commit=")
    assert 'fix="cg approve fancy/ComfyUI-Fancy@' in approvals[0]
    assert lines(result.stdout, "VERDICT")  # the Trust report the agent presents
    assert not lines(result.stdout, "MISSING_SECRET")
    assert not lines(result.stdout, "CONFIRM")  # the pack is the only blocker
