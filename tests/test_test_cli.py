"""`cg test`: Test runs against the fake ComfyUI, kept in the Data folder."""

import json
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from test_validate_cli import add_workflow, read_mapping, write_mapping


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def last_json(out: str) -> dict:
    return json.loads(out.splitlines()[-1])


def test_a_working_workflow_passes_and_its_test_run_is_kept(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")

    code = main(["test", "txt2img", "--json"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    summary = last_json(out)
    assert out.splitlines()[-2].startswith("PASS txt2img")
    run_dir = Path(summary["items"][-1]["dir"])
    assert run_dir.is_relative_to(project / "data" / "test-runs" / "txt2img")
    jobs = sorted(run_dir.glob("*/job.json"))
    assert len(jobs) == 2
    first, second = (json.loads(p.read_text()) for p in jobs)
    assert first["seed"] != second["seed"]
    assert first["params"]["width"] == 256  # the generated test override
    assert list(run_dir.glob("*/image_1.png"))


def fail_lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def test_a_seed_that_does_not_reach_the_workflow_fails_the_test_run(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["params"]["seed"]["binds"] = []
    write_mapping(folder, data)

    code = main(["test", "txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED
    assert fail_lines(out, "SEED_IGNORED")[0].startswith("SEED_IGNORED txt2img param=seed")
    assert out.splitlines()[-1].startswith("FAIL txt2img problems=1 dir=")


def test_dimensions_that_do_not_match_the_request_fail_the_test_run(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["params"]["width"]["binds"] = []  # the graph keeps its own 512
    write_mapping(folder, data)

    code = main(["test", "txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED
    wrong = fail_lines(out, "WRONG_SIZE")
    assert wrong
    assert "is 512x256, requested 256x256" in wrong[0]


def test_an_output_of_the_wrong_media_type_fails_the_test_run(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["outputs"][0]["type"] = "audio"
    write_mapping(folder, data)

    code = main(["test", "txt2img", "--json"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED
    codes = [item["code"] for item in last_json(out)["items"]]
    assert "WRONG_TYPE" in codes
    assert "is png, expected audio" in fail_lines(out, "WRONG_TYPE")[0]


def test_comfyui_errors_fail_the_test_run(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    graph = json.loads((folder / "workflow.json").read_text())
    graph["4"]["class_type"] = "NoSuchLoader"
    (folder / "workflow.json").write_text(json.dumps(graph))

    code = main(["test", "txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED
    assert "NoSuchLoader" in fail_lines(out, "JOB_FAILED")[0]


def test_comfyui_down_has_its_own_exit_code(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    fake_comfy.stop()

    assert main(["test", "txt2img"]) == ExitCode.COMFY_DOWN
    assert capsys.readouterr().out.startswith("COMFY_DOWN ")


def test_an_audio_workflow_passes_when_its_duration_matches(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "music", "music")
    data = read_mapping(folder)
    data["test"]["overrides"]["duration"] = 3
    write_mapping(folder, data)

    assert main(["test", "music"]) == ExitCode.OK, capsys.readouterr().out


def test_a_duration_that_does_not_match_the_request_fails_the_test_run(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "music", "music")
    data = read_mapping(folder)
    data["test"]["overrides"]["duration"] = 3
    data["params"]["duration"]["binds"] = []  # the graph keeps its own 30 seconds
    write_mapping(folder, data)

    code = main(["test", "music"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED
    wrong = fail_lines(out, "WRONG_DURATION")
    assert wrong
    assert "lasts 30.00s, requested 3s" in wrong[0]


def test_job_json_records_workflow_final_params_seed_prompt_id_and_timings(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")

    main(["test", "txt2img", "--json"])

    run_dir = Path(last_json(capsys.readouterr().out)["items"][-1]["dir"])
    job = json.loads(next(run_dir.glob("*/job.json")).read_text())
    assert job["workflow"] == "txt2img"
    assert job["status"] == "success"
    assert job["params"]["seed"] == job["seed"]
    assert {"prompt", "negative_prompt", "width", "height", "steps", "seed"} <= set(job["params"])
    submitted = [r["json"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]
    sent = next(s for s in submitted if s["prompt_id"] == job["prompt_id"])
    assert sent["prompt"]["3"]["inputs"]["seed"] == job["seed"]
    timings = job["timings"]
    assert timings["submitted_at"]
    assert timings["started_at"]
    assert timings["finished_at"]
    assert timings["total_s"] >= timings["run_s"] >= 0
    assert job["outputs"] == [{"name": "image", "type": "image", "file": "image_1.png"}]


def test_the_same_fixture_in_two_slots_and_two_jobs_is_stored_and_uploaded_once(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "edit", "edit_two_refs")

    code = main(["test", "edit"])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert len(fake_comfy.requests("/upload/image")) == 1
    stored = [p for p in (project / "data" / "inputs").iterdir() if p.suffix == ".png"]
    assert len(stored) == 1
    prompts = [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]
    names = {p[node]["inputs"]["image"] for p in prompts for node in ("10", "11")}
    assert len(names) == 1
    name = next(iter(names))
    assert name.startswith("cg/")
    assert (fake_comfy.root / "input" / name).is_file()


def test_a_project_fixture_named_after_the_param_is_used(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "edit", "edit_two_refs")
    (project / "fixtures").mkdir()
    (project / "fixtures" / "image_2.gif").write_bytes(b"GIF89a\x02\x00\x02\x00" + b"\x00" * 20)

    assert main(["test", "edit"]) == ExitCode.OK, capsys.readouterr().out
    assert len(fake_comfy.requests("/upload/image")) == 2
