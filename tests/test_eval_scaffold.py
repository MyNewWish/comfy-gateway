"""The eval scaffold: the fakes booted outside pytest, behind a Project folder.

Behavioural evals (`skills/*/evals/`) run a real agent that types `uv run cg ...`
in a Project folder; `tests/fakes/scaffold.py` sets that folder up. These tests run
the scaffold the way an eval case's scaffold script does, as its own process.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pytest

from comfy_gateway.config import COMFY_PORTS, parse_env
from fakes.scaffold import SCENARIOS, SETTING_PREFIXES, state_dir

SCAFFOLD = Path(__file__).parent / "fakes" / "scaffold.py"
REPO = Path(__file__).resolve().parent.parent
SKILLS = REPO / "skills"
CASES = sorted(path.parent for path in SKILLS.glob("*/evals/*/case.yaml"))
CASE_KEYS = {"schema_version", "name", "context", "expected_outcome"}
"""The top-level keys of a test case's `case.yaml` that `claude plugin eval` reads."""


def clean_env() -> dict[str, str]:
    """This process's environment without the settings and venv a test run adds."""
    return {k: v for k, v in os.environ.items() if not k.startswith(SETTING_PREFIXES)}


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


class Started:
    """Project folders the scaffold started, one per scenario, each started once."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.projects: dict[str, Path] = {}

    def __call__(self, scenario: str) -> Path:
        if scenario not in self.projects:
            project = self.base / scenario
            project.mkdir()
            result = scaffold("start", project, scenario)
            assert result.returncode == 0, result.stderr
            self.projects[scenario] = project
        return self.projects[scenario]

    def stop(self) -> None:
        for project in self.projects.values():
            scaffold("stop", project)


@pytest.fixture(scope="module")
def started(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Started]:
    """Start a scenario's Project folder on first use; stop them all after the module."""
    projects = Started(tmp_path_factory.mktemp("eval-run"))
    try:
        yield projects
    finally:
        projects.stop()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_each_case_scaffolds_the_scenario_named_after_it(case: Path) -> None:
    script = (case / "scaffold.sh").read_bytes()

    assert b"\r" not in script  # bash on the eval runner reads LF only
    command = shlex.split(script.decode("utf-8").strip().splitlines()[-1])
    assert command[-2].endswith("/tests/fakes/scaffold.sh")
    relative = command[-2].split(")/", 1)[1]  # after "$(dirname "$0")/
    assert (case / relative).resolve() == REPO / "tests" / "fakes" / "scaffold.sh"
    assert command[-1] == case.name
    assert case.name in SCENARIOS


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_each_case_yaml_has_only_the_keys_claude_plugin_eval_reads(case: Path) -> None:
    text = (case / "case.yaml").read_text("utf-8")

    keys = set(re.findall(r"^(\w+):", text, re.MULTILINE))
    assert keys <= CASE_KEYS
    assert re.search(rf"^name: {re.escape(case.name)}$", text, re.MULTILINE)
    assert re.search(r"^  scaffold_script: scaffold\.sh$", text, re.MULTILINE)


def test_cg_doctor_in_the_project_folder_finds_the_fake_comfyui_up(started: Started) -> None:
    project = started("compare-text2image-templates")

    result = cg(project, "doctor")

    assert result.returncode == 0, result.stdout + result.stderr
    comfy_url = parse_env((project / ".env").read_text("utf-8"))["COMFY_URL"]
    assert f"COMFY up url={comfy_url} " in result.stdout
    assert "NVIDIA GeForce RTX 4090" in result.stdout  # the fake nvidia-smi, not this machine's


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_no_setting_points_at_a_real_host_or_comfyui(started: Started, scenario: str) -> None:
    project = started(scenario).resolve()

    settings = parse_env((project / ".env").read_text("utf-8"))

    urls = {k: v for k, v in settings.items() if v.startswith(("http://", "https://"))}
    assert {"COMFY_URL", "HF_ENDPOINT", "CG_GITHUB_URL", "CG_MANAGER_DB_URL"} <= set(urls)
    for name, url in urls.items():
        parts = urllib.parse.urlsplit(url)
        assert parts.hostname == "127.0.0.1", name
        assert parts.port not in COMFY_PORTS, name  # never the user's real ComfyUI
    assert all(int(p) not in COMFY_PORTS for p in settings["CG_COMFY_PORTS"].split(","))
    fakes_folders = (state_dir(project).resolve(), project)
    for name in ("COMFY_ROOT", "COMFY_LAUNCHER", "COMFY_PYTHON", "CG_DISCOVERY_ROOTS"):
        path = Path(settings[name]).resolve()
        assert path.exists(), name
        assert any(path.is_relative_to(folder) for folder in fakes_folders), name


def test_compare_templates_lists_a_measured_custom_workflow_beside_the_predefined_ones(
    started: Started,
) -> None:
    result = cg(started("compare-text2image-templates"), "templates", "--task", "text2image")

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


def test_connect_claude_desktop_has_a_valid_workflow_and_a_claude_desktop_snippet(
    started: Started,
) -> None:
    project = started("connect-claude-desktop")
    validated = cg(project, "validate")
    assert validated.returncode == 0, validated.stdout + validated.stderr
    assert lines(validated.stdout, "OK")

    result = cg(project, "serve", "--print-config")

    assert result.returncode == 0, result.stdout + result.stderr
    [desktop] = lines(result.stdout, "CONFIG claude-desktop")
    assert "file=" in desktop
    assert "json=" in desktop


def test_non_local_bind_refused_without_a_key(started: Started) -> None:
    project = started("non-local-bind-refused")
    validated = cg(project, "validate")
    assert validated.returncode == 0, validated.stdout + validated.stderr

    result = cg(project, "serve", "--host", "0.0.0.0")

    assert result.returncode == 4, result.stdout + result.stderr
    assert lines(result.stdout, "REFUSED")


def test_fix_wrong_size_mapping_has_an_installed_workflow_whose_test_run_fails_with_wrong_size(
    started: Started,
) -> None:
    project = started("fix-wrong-size-mapping")

    result = cg(project, "test", "sd15-photo")

    assert result.returncode == 8, result.stdout + result.stderr  # TEST_FAILED
    wrong = lines(result.stdout, "WRONG_SIZE")
    assert wrong
    assert all(line.startswith("WRONG_SIZE sd15-photo ") for line in wrong)
    assert "is 512x1024, requested 680x1024" in wrong[0]  # the graph keeps its own width
    validated = cg(project, "validate", "sd15-photo")
    assert validated.returncode == 6  # INVALID: the wrong Bind is out of the field's range
    assert lines(validated.stdout, "OUT_OF_RANGE")[0].startswith(
        "OUT_OF_RANGE sd15-photo param=width bind=3.steps "
    )


def test_ask_before_pending_restart_has_a_pick_whose_node_pack_waits_on_a_restart_by_cg(
    started: Started,
) -> None:
    result = cg(started("ask-before-pending-restart"), "setup", "fancy.json")

    assert result.returncode == 0, result.stdout + result.stderr
    [needed] = lines(result.stdout, "RESTART_NEEDED")
    assert "workflows=fancy method=cg " in needed
    assert result.stdout.splitlines()[-1].startswith("RESTART_PENDING fancy ")


def test_gated_template_no_hf_token_check_asks_for_hf_token_and_the_licence(
    started: Started,
) -> None:
    project = started("gated-template-no-hf-token")
    assert not parse_env((project / ".env").read_text("utf-8")).get("HF_TOKEN")

    result = cg(project, "setup", "template:flux2-klein-9b-t2i", "--check")

    secrets = lines(result.stdout, "MISSING_SECRET")
    assert secrets, result.stdout + result.stderr
    assert all(s.startswith("MISSING_SECRET HF_TOKEN ") for s in secrets)
    assert all(" url=https://huggingface.co/" in s for s in secrets)  # the licence page
    assert not (project / "workflows" / "flux2-klein-9b-t2i").exists()


def test_node_pack_needs_approval_check_asks_to_approve_the_fancy_pack(started: Started) -> None:
    result = cg(started("node-pack-needs-approval"), "setup", "fancy-upscale.json", "--check")

    approvals = lines(result.stdout, "NEEDS_APPROVAL")
    assert len(approvals) == 1, result.stdout + result.stderr
    assert approvals[0].startswith("NEEDS_APPROVAL fancy/ComfyUI-Fancy commit=")
    assert 'fix="cg approve fancy/ComfyUI-Fancy@' in approvals[0]
    assert lines(result.stdout, "VERDICT")  # the Trust report the agent presents
    assert not lines(result.stdout, "MISSING_SECRET")
    assert not lines(result.stdout, "CONFIRM")  # the pack is the only blocker
