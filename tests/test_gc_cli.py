"""`cg gc`: prunes the gateway's own inputs from the Data folder and ComfyUI's input folder."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.jobs import JOB_FILE, Job, Jobs
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from test_validate_cli import add_workflow

PNG = (
    Path(__file__).parent.parent / "src" / "comfy_gateway" / "fixtures" / "image.png"
).read_bytes()
DAY = 24 * 3600


def other_png(n: int) -> bytes:
    """A distinct image: the bundled PNG plus trailing bytes (still sniffs as PNG)."""
    return PNG + bytes([n]) * 8


@pytest.fixture
def allowed(tmp_path: Path) -> Path:
    folder = tmp_path / "allowed"
    folder.mkdir()
    return folder


@pytest.fixture
def project(
    project_dir: Path, fake_comfy: FakeComfy, allowed: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    with (project_dir / ".env").open("a") as env:
        env.write(f"ALLOWED_INPUT_DIRS={allowed}\nCOMFY_ROOT={fake_comfy.root}\n")
    add_workflow(project_dir, "edit", "edit_two_refs")
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def run_edit(project: Path, allowed: Path, *images: bytes) -> Job:
    paths: list[str] = []
    for n, data in enumerate(images):
        path = allowed / f"ref{n}-{time.monotonic_ns()}.png"
        path.write_bytes(data)
        paths.append(str(path))
    with Jobs(Config.load(project)) as jobs:
        job = jobs.run("edit", {"image_1": paths[0], "image_2": paths[-1]}, timeout=30)
    assert job.status == "success", job.error
    return job


def age(job: Job, days: float, comfy_input: Path) -> None:
    """Make a Job and the inputs it used look `days` old."""
    then = time.time() - days * DAY
    record = json.loads((job.folder / JOB_FILE).read_text())
    for key in ("submitted_at", "started_at", "finished_at"):
        record["timings"][key] = datetime.fromtimestamp(then, timezone.utc).isoformat()
    (job.folder / JOB_FILE).write_text(json.dumps(record))
    for stored in job.inputs.values():
        os.utime(stored.path, (then, then))
    for name in job.params.values():
        if isinstance(name, str) and name.startswith("cg/"):
            uploaded = comfy_input / name
            if uploaded.exists():
                os.utime(uploaded, (then, then))


def uploaded_cache(project: Path) -> dict[str, dict[str, str]]:
    return json.loads((project / "data" / "inputs" / "uploaded.json").read_text())


def test_old_unreferenced_inputs_are_removed_and_inputs_of_recent_jobs_kept(
    project: Path, fake_comfy: FakeComfy, allowed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = run_edit(project, allowed, other_png(1))
    shared = run_edit(project, allowed, other_png(2))
    recent = run_edit(project, allowed, other_png(2), other_png(3))
    age(old, 40, fake_comfy.root / "input")
    age(
        shared, 40, fake_comfy.root / "input"
    )  # its input is also used by `recent`, which stays new
    old_sha = old.inputs["image_1"].sha256
    old_upload = fake_comfy.root / "input" / old.params["image_1"]
    assert old_upload.exists()

    code = main(["gc", "--older-than", "30d", "--json"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not old.inputs["image_1"].path.exists()
    assert not old_upload.exists()
    for name in ("image_1", "image_2"):
        assert recent.inputs[name].path.exists()
        assert (fake_comfy.root / "input" / recent.params[name]).exists()
    cache = uploaded_cache(project)[fake_comfy.url]
    assert old_sha not in cache
    assert recent.inputs["image_1"].sha256 in cache
    removed = [line for line in out.splitlines() if line.startswith("REMOVED ")]
    assert len(removed) == 2
    assert all(f"sha256={old_sha}" in line for line in removed)
    summary = json.loads(out.splitlines()[-1])
    assert summary["items"][-1]["code"] == "GC"
    assert summary["items"][-1]["removed"] == "2"

    # The Jobs themselves (outputs and job.json) are not inputs and are left alone.
    assert (old.folder / JOB_FILE).exists()


def test_files_the_gateway_did_not_create_are_never_touched(
    project: Path, fake_comfy: FakeComfy, allowed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = run_edit(project, allowed, other_png(4))
    age(job, 40, fake_comfy.root / "input")
    comfy_input = fake_comfy.root / "input"
    inputs = project / "data" / "inputs"
    foreign = [
        comfy_input / "mine.png",  # the user's own ComfyUI input
        comfy_input / "cg" / "0123456789abcdef.png",  # another Project folder's upload
        comfy_input / "elsewhere" / "pic.png",  # named in a tampered cache entry
        inputs / "notes.txt",
        inputs / "0123.png",
    ]
    for path in foreign:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PNG)
        os.utime(path, (0, 0))
    cache = uploaded_cache(project)
    cache[fake_comfy.url]["f" * 64] = "elsewhere/pic.png"
    cache[fake_comfy.url]["e" * 64] = "cg/../mine.png"
    (inputs / "uploaded.json").write_text(json.dumps(cache))

    code = main(["gc", "--older-than", "1h"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert all(path.exists() for path in foreign), out
    assert (inputs / "uploaded.json").exists()
    assert not job.inputs["image_1"].path.exists()
    assert len([line for line in out.splitlines() if line.startswith("REMOVED ")]) == 2


def test_dry_run_lists_what_would_be_removed_and_removes_nothing(
    project: Path, fake_comfy: FakeComfy, allowed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = run_edit(project, allowed, other_png(5))
    age(job, 10, fake_comfy.root / "input")
    upload = fake_comfy.root / "input" / job.params["image_1"]
    stored = job.inputs["image_1"].path
    cache_before = uploaded_cache(project)

    code = main(["gc", "--older-than", "1w", "--dry-run"])

    out = capsys.readouterr().out.splitlines()
    assert code == ExitCode.OK
    assert stored.exists() and upload.exists()
    assert uploaded_cache(project) == cache_before
    listed = [line for line in out if line.startswith("WOULD_REMOVE ")]
    assert {line.split()[1] for line in listed} == {str(stored), str(upload.resolve())}
    assert not [line for line in out if line.startswith("REMOVED ")]
    assert out[-1].endswith("dry_run=true")

    assert main(["gc", "--older-than", "2w", "--dry-run"]) == ExitCode.OK
    assert "WOULD_REMOVE" not in capsys.readouterr().out  # 10 days old is newer than 2 weeks


def test_without_comfy_root_only_the_data_folder_is_pruned(
    project: Path, fake_comfy: FakeComfy, allowed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = run_edit(project, allowed, other_png(6))
    age(job, 40, fake_comfy.root / "input")
    env = project / ".env"
    env.write_text(env.read_text().replace("COMFY_ROOT=", "# COMFY_ROOT="))

    code = main(["gc", "--older-than", "30d"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK
    assert "SKIPPED comfy-inputs" in out
    assert not job.inputs["image_1"].path.exists()
    assert (fake_comfy.root / "input" / job.params["image_1"]).exists()
    assert job.inputs["image_1"].sha256 in uploaded_cache(project)[fake_comfy.url]


@pytest.mark.parametrize("bad", ["30", "soon", "-1d", "3y"])
def test_an_unreadable_age_is_a_usage_error(
    project: Path, bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["gc", f"--older-than={bad}"]) == ExitCode.USAGE
    assert capsys.readouterr().out.startswith("BAD_AGE ")
