"""Jobs: reference inputs by content hash, Job folders and cancelling only our own prompts.

These go through `Jobs`, the interface the server's routes and MCP tools call,
against the fake ComfyUI (and the fake internet for URL inputs).
"""

import base64
import json
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.config import Config
from comfy_gateway.jobs import JOB_FILE, JobError, Jobs, runner
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy
from test_validate_cli import add_workflow

PNG = (
    Path(__file__).parent.parent / "src" / "comfy_gateway" / "fixtures" / "image.png"
).read_bytes()


@pytest.fixture
def allowed(tmp_path: Path) -> Path:
    folder = tmp_path / "allowed"
    folder.mkdir()
    return folder


@pytest.fixture
def jobs(project_dir: Path, fake_comfy: FakeComfy, allowed: Path) -> Iterator[Jobs]:
    with (project_dir / ".env").open("a") as env:
        env.write(f"ALLOWED_INPUT_DIRS={allowed}\n")
    add_workflow(project_dir, "edit", "edit_two_refs")
    add_workflow(project_dir, "txt2img")
    with Jobs(Config.load(project_dir)) as jobs:
        yield jobs


def uploads(fake: FakeComfy) -> int:
    return len(fake.requests("/upload/image"))


def submitted(fake: FakeComfy) -> list[dict[str, Any]]:
    return [r["json"] for r in fake.requests("/prompt") if r["method"] == "POST"]


def test_the_same_image_given_as_path_url_and_base64_is_stored_and_uploaded_once(
    jobs: Jobs,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    allowed: Path,
    project_dir: Path,
) -> None:
    (allowed / "ref.png").write_bytes(PNG)
    url = fake_internet.hf_url(fake_internet.hf_file("org/refs", "ref.png", PNG))
    b64 = base64.b64encode(PNG).decode()

    first = jobs.run("edit", {"image_1": str(allowed / "ref.png"), "image_2": url}, timeout=30)
    second = jobs.run("edit", {"image_1": b64, "image_2": f"data:image/png;base64,{b64}"})

    assert first.status == second.status == "success"
    assert uploads(fake_comfy) == 1
    assert len(list((project_dir / "data" / "inputs").glob("*.png"))) == 1
    names = {p["prompt"][n]["inputs"]["image"] for p in submitted(fake_comfy) for n in ("10", "11")}
    assert len(names) == 1


def test_a_new_jobs_instance_reuses_earlier_uploads(
    jobs: Jobs, fake_comfy: FakeComfy, allowed: Path, project_dir: Path
) -> None:
    (allowed / "ref.png").write_bytes(PNG)
    request = {"image_1": str(allowed / "ref.png"), "image_2": str(allowed / "ref.png")}
    jobs.run("edit", request)

    with Jobs(Config.load(project_dir)) as fresh:
        fresh.run("edit", request)

    assert uploads(fake_comfy) == 1


def test_paths_outside_allowed_input_dirs_are_rejected(
    jobs: Jobs, fake_comfy: FakeComfy, tmp_path: Path, allowed: Path
) -> None:
    outside = tmp_path / "secret.png"
    outside.write_bytes(PNG)
    sneaky = allowed / ".." / "secret.png"

    for path in (outside, sneaky):
        with pytest.raises(JobError, match="outside ALLOWED_INPUT_DIRS"):
            jobs.submit("edit", {"image_1": str(path), "image_2": str(path)})

    assert uploads(fake_comfy) == 0
    assert submitted(fake_comfy) == []


def test_without_allowed_input_dirs_no_local_path_is_accepted(
    project_dir: Path, fake_comfy: FakeComfy, tmp_path: Path
) -> None:
    add_workflow(project_dir, "edit", "edit_two_refs")
    (tmp_path / "ref.png").write_bytes(PNG)

    path = str(tmp_path / "ref.png")
    with (
        Jobs(Config.load(project_dir)) as fresh,
        pytest.raises(JobError, match="outside ALLOWED_INPUT_DIRS"),
    ):
        fresh.submit("edit", {"image_1": path, "image_2": path})


def test_bad_requests_are_job_errors(jobs: Jobs) -> None:
    with pytest.raises(JobError, match="no Workflow"):
        jobs.submit("nope", {})
    with pytest.raises(JobError, match="unknown param"):
        jobs.submit("txt2img", {"prompt": "a cat", "colour": "red"})
    with pytest.raises(JobError, match="not a path, an http"):
        jobs.submit("edit", {"image_1": "!!not base64!!", "image_2": "x"})


def test_outputs_go_to_a_dated_job_folder_with_job_json(jobs: Jobs, project_dir: Path) -> None:
    job = jobs.run("txt2img", {"prompt": "a cat", "width": 128, "height": 64})

    assert job.status == "success"
    day = time.strftime("%Y-%m-%d")
    assert job.folder == project_dir / "data" / "outputs" / day / job.id
    record = json.loads((job.folder / JOB_FILE).read_text())
    assert record["params"]["prompt"] == "a cat"
    assert isinstance(record["seed"], int)
    assert (job.folder / record["outputs"][0]["file"]).read_bytes()[:4] == b"\x89PNG"


def test_progress_arrives_over_the_websocket(jobs: Jobs) -> None:
    seen: list[tuple[int, int]] = []

    job = jobs.run(
        "txt2img", {"prompt": "a cat"}, on_progress=lambda p: seen.append((p.value, p.max))
    )

    assert job.status == "success"
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_lines_logged_from_two_threads_at_once_are_all_kept(tmp_path: Path) -> None:
    # The submitting thread and the websocket listener both log to the same job.log.
    job = runner.Job("j", "txt2img", tmp_path / "j", {}, None, "p")

    def write(who: str) -> None:
        for n in range(200):
            job.log(f"{who} {n}")

    threads = [threading.Thread(target=write, args=(who,)) for who in ("a", "b", "c")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = (job.folder / "job.log").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split(" ", 1)[1] for line in lines) == sorted(
        f"{who} {n}" for who in ("a", "b", "c") for n in range(200)
    )


def test_a_job_waits_for_progress_that_lags_behind_comfyuis_history(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The history says done before the gateway has read the websocket messages before it.
    dispatch = runner._Listener._dispatch  # pyright: ignore[reportPrivateUsage]

    def slow(self: Any, raw: str | bytes) -> None:
        time.sleep(0.2)
        dispatch(self, raw)

    monkeypatch.setattr(runner._Listener, "_dispatch", slow)  # pyright: ignore[reportPrivateUsage]
    seen: list[tuple[int, int]] = []

    job = jobs.run(
        "txt2img", {"prompt": "a cat"}, on_progress=lambda p: seen.append((p.value, p.max))
    )

    assert job.status == "success"
    assert seen == [(1, 3), (2, 3), (3, 3)]


def foreign_prompt(fake: FakeComfy) -> str:
    """Another app's prompt, submitted straight to ComfyUI."""
    graph = json.loads(
        (Path(__file__).parent / "fixtures" / "workflows" / "txt2img.json").read_text()
    )
    body = json.dumps({"prompt": graph, "client_id": "someone-else"}).encode()
    request = urllib.request.Request(
        f"{fake.url}/prompt", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())["prompt_id"]


def foreign_status(fake: FakeComfy, prompt_id: str, timeout: float = 20) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{fake.url}/history/{prompt_id}") as response:
            entry = json.loads(response.read()).get(prompt_id)
        if entry:
            return entry["status"]["status_str"]
        time.sleep(0.1)
    raise TimeoutError(prompt_id)


def test_cancelling_a_queued_job_deletes_only_its_prompt(jobs: Jobs, fake_comfy: FakeComfy) -> None:
    fake_comfy.configure(exec_delay=0.2)
    other = foreign_prompt(fake_comfy)
    job = jobs.submit("txt2img", {"prompt": "a cat"})

    assert jobs.cancel(job.id)
    jobs.wait(job, timeout=1)

    assert job.status == "cancelled"
    assert [r["json"] for r in fake_comfy.requests("/queue") if r["method"] == "POST"] == [
        {"delete": [job.prompt_id]}
    ]
    assert fake_comfy.requests("/interrupt") == []
    assert foreign_status(fake_comfy, other) == "success"


def test_cancelling_a_running_job_interrupts_only_its_prompt(
    jobs: Jobs, fake_comfy: FakeComfy
) -> None:
    fake_comfy.configure(exec_delay=0.3)
    job = jobs.submit("txt2img", {"prompt": "a cat"})
    other = foreign_prompt(fake_comfy)
    while job.prompt_id not in jobs.client.queue()[0]:
        time.sleep(0.05)

    assert jobs.cancel(job.id)
    jobs.wait(job, timeout=20)

    assert job.status == "cancelled"
    assert [r.get("json") for r in fake_comfy.requests("/interrupt")] == [
        {"prompt_id": job.prompt_id}
    ]
    assert foreign_status(fake_comfy, other) == "success"


def test_prompts_the_gateway_did_not_submit_are_never_touched(
    jobs: Jobs, fake_comfy: FakeComfy
) -> None:
    fake_comfy.configure(exec_delay=0.2)
    other = foreign_prompt(fake_comfy)

    assert not jobs.cancel(other)
    assert not jobs.cancel("no-such-job")

    assert fake_comfy.requests("/interrupt") == []
    assert [r for r in fake_comfy.requests("/queue") if r["method"] == "POST"] == []
    assert foreign_status(fake_comfy, other) == "success"
