"""`cg test --level`: what each test level sends to ComfyUI, per Task, and the tested state."""

import json
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models
from test_validate_cli import add_workflow, read_mapping, write_mapping


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def prompts(fake_comfy: FakeComfy) -> list[dict[str, Any]]:
    return [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]


def inputs_sent(fake_comfy: FakeComfy, *names: str) -> list[tuple[Any, ...]]:
    """Per submitted prompt, the values of the first node that has every input in `names`."""
    sent: list[tuple[Any, ...]] = []
    for prompt in prompts(fake_comfy):
        for node in prompt.values():
            inputs = node.get("inputs", {})
            if all(name in inputs for name in names):
                sent.append(tuple(inputs[name] for name in names))
                break
    return sent


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


@pytest.mark.parametrize(
    ("level", "sizes"),
    [
        # The txt2img fixture is 512x768 by default: quick keeps its shape at about 1K.
        ("quick", [(680, 1024), (680, 1024)]),
        ("standard", [(1024, 1024), (1024, 1024)]),
        ("full", [(1024, 1024), (1024, 1024), (2048, 2048)]),
    ],
)
def test_each_level_sends_its_image_size_to_comfyui(
    project: Path,
    fake_comfy: FakeComfy,
    capsys: pytest.CaptureFixture[str],
    level: str,
    sizes: list[tuple[int, int]],
) -> None:
    add_workflow(project, "txt2img")

    code = main(["test", "txt2img", "--level", level])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert inputs_sent(fake_comfy, "width", "height") == sizes
    assert out.splitlines()[-1].startswith(f"PASS txt2img level={level} dir=")


@pytest.mark.parametrize(
    ("level", "steps"),
    [
        # quick keeps the generated Mapping's one-step test override; the reference
        # runs use the Workflow's default 20 steps, so their times are comparable.
        ("quick", [1, 1]),
        ("standard", [20, 20]),
        ("full", [20, 20, 20]),
    ],
)
def test_reference_levels_run_the_workflows_default_steps(
    project: Path,
    fake_comfy: FakeComfy,
    capsys: pytest.CaptureFixture[str],
    level: str,
    steps: list[int],
) -> None:
    add_workflow(project, "txt2img")

    code = main(["test", "txt2img", "--level", level])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert [s for (s,) in inputs_sent(fake_comfy, "steps")] == steps


def add_video_workflow(project: Path) -> Path:
    """A text2video Workflow, 640x360 by default, whose frame count follows `duration` (8 fps)."""
    folder = add_workflow(project, "clip", "video")
    data = read_mapping(folder)
    data["params"]["duration"] = {"type": "number", "default": 1, "min": 0.5, "binds": []}
    data["params"]["batch_size"].update(
        {"from": "duration", "transform": [{"mul": 8}, {"round_to": 1}]}
    )
    write_mapping(folder, data)
    return folder


@pytest.mark.parametrize(
    ("level", "sent"),
    [
        # quick keeps the Mapping's small test size (256x256) and asks for 1 s.
        ("quick", [(256, 256, 8), (256, 256, 8)]),
        ("standard", [(768, 432, 40), (768, 432, 40)]),
        ("full", [(768, 432, 40), (768, 432, 40), (1920, 1080, 40)]),
    ],
)
def test_each_level_sends_its_video_size_and_duration_to_comfyui(
    project: Path,
    fake_comfy: FakeComfy,
    capsys: pytest.CaptureFixture[str],
    level: str,
    sent: list[tuple[int, int, int]],
) -> None:
    add_video_workflow(project)

    code = main(["test", "clip", "--level", level])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert inputs_sent(fake_comfy, "width", "height", "batch_size") == sent


@pytest.mark.parametrize(
    ("level", "seconds"),
    [("quick", [5, 5]), ("standard", [30, 30]), ("full", [30, 30])],
)
def test_each_level_sends_its_audio_duration_and_audio_has_no_large_run(
    project: Path,
    fake_comfy: FakeComfy,
    capsys: pytest.CaptureFixture[str],
    level: str,
    seconds: list[int],
) -> None:
    add_workflow(project, "music", "music")

    code = main(["test", "music", "--level", level])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert [s for (s,) in inputs_sent(fake_comfy, "seconds")] == seconds


def recorded_level(project: Path, workflow: str) -> Any:
    path = project / "workflows" / workflow / "tested.json"
    return json.loads(path.read_text())["level"] if path.exists() else None


def test_passing_a_level_records_it_and_skip_marks_the_workflow_untested(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    assert recorded_level(project, "txt2img") is None

    assert main(["test", "txt2img", "--level", "quick"]) == ExitCode.OK
    assert recorded_level(project, "txt2img") == "quick"
    sent = len(prompts(fake_comfy))
    capsys.readouterr()

    code = main(["test", "txt2img", "--level", "skip"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert out.splitlines() == ["UNTESTED txt2img level=skip"]
    assert len(prompts(fake_comfy)) == sent
    assert recorded_level(project, "txt2img") is None


def test_a_failed_test_run_does_not_record_its_level(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    assert main(["test", "txt2img", "--level", "quick"]) == ExitCode.OK
    data = read_mapping(folder)
    data["params"]["width"]["binds"] = []  # the graph keeps its own 512
    write_mapping(folder, data)

    code = main(["test", "txt2img", "--level", "standard"])

    out = capsys.readouterr().out
    assert code == ExitCode.TEST_FAILED, out
    assert out.splitlines()[-1].startswith("FAIL txt2img problems=")
    assert "level=standard" in out.splitlines()[-1]
    assert recorded_level(project, "txt2img") == "quick"


def test_without_a_level_a_custom_workflow_is_tested_and_recorded_at_quick(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")

    code = main(["test", "txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert inputs_sent(fake_comfy, "width", "height") == [(680, 1024), (680, 1024)]
    assert out.splitlines()[-1].startswith("PASS txt2img level=quick dir=")
    assert recorded_level(project, "txt2img") == "quick"


def test_without_a_level_a_predefined_template_is_tested_and_recorded_at_standard(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "z-image-turbo")
    code = main(["setup", "template:z-image-turbo", "--test", "skip"])
    assert code == ExitCode.OK, capsys.readouterr().out

    code = main(["test", "z-image-turbo"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert inputs_sent(fake_comfy, "width", "height") == [(1024, 1024), (1024, 1024)]
    assert out.splitlines()[-1].startswith("PASS z-image-turbo level=standard dir=")
    assert recorded_level(project, "z-image-turbo") == "standard"


def test_full_reports_a_large_run_out_of_memory_without_failing_the_workflow(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "txt2img")
    fake_comfy.configure(oom_above=1024 * 1024)  # the 2K large run does not fit

    code = main(["test", "txt2img", "--level", "full"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    [oom] = lines(out, "LARGE_RUN_OOM")
    assert oom.startswith("LARGE_RUN_OOM txt2img job=")
    assert "out of memory" in oom
    assert out.splitlines()[-1].startswith("PASS txt2img level=full ")
    assert json.loads((project / "workflows" / "txt2img" / "tested.json").read_text()) == {
        "level": "full"
    }


def test_level_sizes_stay_within_the_params_limits(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["params"]["width"]["max"] = 1536
    data["params"]["height"]["max"] = 1200
    write_mapping(folder, data)

    code = main(["test", "txt2img", "--level", "full"])

    assert code == ExitCode.OK, capsys.readouterr().out
    # 2048x2048 asked; the width Param stops at 1536, the height at 1200 (a multiple of 8).
    assert inputs_sent(fake_comfy, "width", "height")[-1] == (1536, 1200)


def test_a_level_never_sends_a_size_of_zero(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = add_workflow(project, "txt2img")
    data = read_mapping(folder)
    data["params"]["width"].update({"min": None, "max": 4, "multiple_of": 8})
    write_mapping(folder, data)

    code = main(["test", "txt2img", "--level", "standard"])

    out = capsys.readouterr().out
    # No multiple of 8 fits under 4: the level asks for one multiple, which the
    # Mapping refuses, rather than an empty image.
    assert code == ExitCode.TEST_FAILED, out
    assert not [w for w, _ in inputs_sent(fake_comfy, "width", "height") if w == 0]
    assert "width: 8 is above the maximum 4" in out


def test_a_predefined_template_is_sized_for_the_task_its_template_serves(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "ltx-t2v")
    assert main(["setup", "template:ltx-t2v"]) == ExitCode.OK, capsys.readouterr().out
    before = len(prompts(fake_comfy))

    code = main(["test", "ltx-t2v", "--level", "standard"])

    assert code == ExitCode.OK, capsys.readouterr().out
    # text2video reference job: 5 s (121 frames at 24 fps) at 768 px on the long side.
    sent = inputs_sent(fake_comfy, "width", "height", "length")[before:]
    assert sent == [(768, 512, 121), (768, 512, 121)]


def test_a_level_only_sets_params_the_workflow_has(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workflow(project, "edit", "edit_two_refs")  # image2image without width or height

    code = main(["test", "edit", "--level", "full"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    # No size to make larger: the two standard Jobs and no large run.
    assert len(prompts(fake_comfy)) == 2
    assert out.splitlines()[-1].startswith("PASS edit level=full ")
