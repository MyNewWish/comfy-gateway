"""`cg validate`: checks each Workflow folder against the running ComfyUI's node definitions."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import mapping
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, free_port

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
RECORDED = Path(__file__).parent / "fakes" / "recorded" / "object_info.json"


def add_workflow(project: Path, name: str, fixture: str = "txt2img") -> Path:
    """A Workflow folder with the fixture graph and its generated Mapping."""
    folder = project / "workflows" / name
    folder.mkdir(parents=True)
    shutil.copy(FIXTURES / f"{fixture}.json", folder / "workflow.json")
    graph = json.loads((folder / "workflow.json").read_text())
    generated = mapping.generate(name, graph, json.loads(RECORDED.read_text()))
    write_mapping(folder, generated.to_dict())
    return folder


def read_mapping(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "mapping.json").read_text())


def write_mapping(folder: Path, data: dict[str, Any]) -> None:
    (folder / "mapping.json").write_text(json.dumps(data, indent=2))


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def test_valid_workflows_are_reported_ok(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    add_workflow(project, "edit", "edit_two_refs")

    code = main(["validate"])

    assert capsys.readouterr().out.splitlines() == ["OK edit", "OK txt2img"]
    assert code == ExitCode.OK
    assert fake_comfy.requests("/object_info")


def test_each_problem_is_one_line_and_the_exit_code_says_validation_failed(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["params"]["steps"]["binds"].append({"to": "99.steps", "title": "Gone"})
    data["params"]["width"]["default"] = 513
    write_mapping(folder, data)

    code = main(["validate", "txt2img"])

    lines = capsys.readouterr().out.splitlines()
    assert code == ExitCode.VALIDATION_FAILED
    assert lines[0].startswith("MISSING_NODE txt2img param=steps bind=99.steps detail=")
    assert lines[1].startswith("OUT_OF_RANGE txt2img param=width detail=")
    assert lines[-1] == "INVALID txt2img problems=2"


def test_only_the_named_workflows_are_checked(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "good")
    bad = add_workflow(project, "bad")
    write_mapping(bad, {**read_mapping(bad), "outputs": []})

    assert main(["validate", "good"]) == ExitCode.OK
    assert capsys.readouterr().out.splitlines() == ["OK good"]


def test_an_unreadable_mapping_is_a_validation_failure(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    (folder / "mapping.json").write_text("{not json")

    code = main(["validate"])

    assert code == ExitCode.VALIDATION_FAILED
    assert capsys.readouterr().out.startswith("INVALID_MAPPING txt2img detail=")


def test_an_unknown_workflow_name_is_an_error(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "nope"]) == ExitCode.ERROR
    assert capsys.readouterr().out.startswith("NOT_FOUND nope")


def test_json_summary_lists_the_problems(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = add_workflow(project, "txt2img")
    write_mapping(folder, {**read_mapping(folder), "outputs": []})

    main(["validate", "--json"])

    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["exit_code"] == ExitCode.VALIDATION_FAILED
    assert {"code": "MISSING_OUTPUT", "subject": "txt2img"}.items() <= summary["items"][0].items()


def test_comfyui_down_has_its_own_exit_code(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    monkeypatch.setenv("COMFY_URL", f"http://127.0.0.1:{free_port()}")

    assert main(["validate"]) == ExitCode.COMFY_DOWN
    assert capsys.readouterr().out.startswith("COMFY_DOWN ")


def test_no_comfyui_url_is_reported_as_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "bare"
    (project / "workflows").mkdir(parents=True)
    (project / ".env").write_text("CG_DATA_DIR=data\n")
    monkeypatch.setenv("CG_PROJECT_DIR", str(project))
    monkeypatch.delenv("COMFY_URL", raising=False)
    add_workflow(project, "txt2img")

    assert main(["validate"]) == ExitCode.COMFY_DOWN
    assert "cg doctor" in capsys.readouterr().out
