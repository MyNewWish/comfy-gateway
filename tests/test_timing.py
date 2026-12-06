"""Job run times: every Job records its seconds and cost Params in `job.json`, and the
inventory (`cg templates`) shows the median time of this machine's runs of each Workflow
at its Task's reference job, or `not_measured`."""

import json
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi
from template_helpers import install_models
from test_inventory import rows
from test_validate_cli import add_workflow


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    return project_dir


def run_jobs(project: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text())
        for path in (project / "data" / "test-runs").glob("*/*/*/job.json")
    ]


def test_a_test_run_records_each_jobs_seconds_and_cost_params(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")

    code = main(["test", "txt2img", "--level", "standard"])

    assert code == ExitCode.OK, capsys.readouterr().out
    jobs = run_jobs(project)
    assert len(jobs) == 2
    for job in jobs:
        assert isinstance(job["seconds"], (int, float))
        assert job["seconds"] >= 0
        # standard runs the Workflow's default 20 steps; prompt and seed do not decide cost.
        assert job["cost"] == {"width": 1024, "height": 1024, "steps": 20}


def test_a_custom_workflow_never_run_at_its_reference_job_is_not_measured(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    assert main(["test", "txt2img", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out

    assert main(["templates"]) == ExitCode.OK
    assert rows(capsys.readouterr().out)["txt2img"]["time"] == "not_measured"


def test_a_standard_test_run_gives_a_custom_workflow_its_measured_time(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    assert main(["test", "txt2img", "--level", "standard"]) == ExitCode.OK, capsys.readouterr().out

    assert main(["templates"]) == ExitCode.OK
    time = rows(capsys.readouterr().out)["txt2img"]["time"]
    assert float(time) >= 0


def record_job(
    project: Path,
    where: str,
    workflow: str,
    seconds: float,
    size: int,
    status: str = "success",
    steps: int = 20,
) -> None:
    """A `job.json` as a past Job left it, under `test-runs/` or `outputs/`."""
    n = len(list((project / "data").glob("**/job.json")))
    folder = (
        project / "data" / "test-runs" / workflow / "20260101-000000" / f"job-{n}"
        if where == "test-runs"
        else project / "data" / "outputs" / "2026-01-01" / f"job-{n}"
    )
    folder.mkdir(parents=True)
    job = {
        "id": f"job-{n}",
        "workflow": workflow,
        "status": status,
        "params": {"prompt": "a cat", "width": size, "height": size, "steps": steps},
        "seconds": seconds,
        "cost": {"width": size, "height": size, "steps": steps},
    }
    (folder / "job.json").write_text(json.dumps(job))


def test_the_time_is_the_median_of_successful_runs_within_12_percent_of_the_reference(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")  # text2image: the reference job is 1024x1024.
    record_job(project, "test-runs", "txt2img", 10, 1024)
    record_job(project, "outputs", "txt2img", 20, 1024)
    record_job(project, "outputs", "txt2img", 30, 1100)  # +7%: counts.
    record_job(project, "test-runs", "txt2img", 50, 940)  # -8%: counts.
    record_job(project, "outputs", "txt2img", 1, 512)  # Another size.
    record_job(project, "outputs", "txt2img", 900, 1200)  # +17%: too big.
    record_job(project, "outputs", "txt2img", 2, 1024, status="error")
    record_job(project, "outputs", "other", 3, 1024)  # Another Workflow.
    record_job(project, "outputs", "txt2img", 4, 1024, steps=1)  # Not the default 20 steps.

    assert main(["templates"]) == ExitCode.OK
    assert rows(capsys.readouterr().out)["txt2img"]["time"] == "25"


def test_an_installed_predefined_template_shows_the_time_its_standard_test_run_took(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    install_models(fake_comfy, "z-image-turbo")
    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out
    code = main(["test", "z-image-turbo", "--level", "standard"])
    assert code == ExitCode.OK, capsys.readouterr().out

    assert main(["templates"]) == ExitCode.OK
    listed = rows(capsys.readouterr().out)
    assert float(listed["z-image-turbo"]["time"]) >= 0
    assert listed["flux2-klein-txt2img"]["time"] == "not_measured"
