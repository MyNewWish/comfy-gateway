"""The `qwen-image-edit` Predefined Template: two numbered references."""

import base64
from pathlib import Path

import pytest

import comfy_gateway.templates
from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.jobs import Jobs
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models, lines, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "qwen-image-edit")
    return project_dir


def test_qwen_image_edit_prompt_guide_explains_image_1_and_image_2(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:qwen-image-edit"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "qwen-image-edit")
    guide = mapping["prompt_guide"]
    assert {"image_1", "image_2"} <= set(mapping["params"])
    assert "image_1" in guide and "image_2" in guide
    assert '"image 1"' in guide and '"image 2"' in guide
    assert "image 2" in mapping["test"]["overrides"]["prompt"]


def test_qwen_image_edit_test_run_uses_two_different_reference_fixtures(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:qwen-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    # The Template's own fixtures land in the Project, per Workflow, where the user can swap them.
    fixtures = project / "fixtures" / "qwen-image-edit"
    assert sorted(p.stem for p in fixtures.iterdir()) == ["image_1", "image_2"]
    assert lines(out, "FIXTURE")
    assert len(fake_comfy.requests("/upload/image")) == 2
    first = submitted(fake_comfy)[0]
    assert first["7"]["inputs"]["image"] != first["8"]["inputs"]["image"]


def test_qwen_image_edit_job_with_one_reference_prunes_the_second_loader(
    project: Path, fake_comfy: FakeComfy
) -> None:
    assert main(["setup", "template:qwen-image-edit", "--test", "skip"]) == ExitCode.OK
    assert (
        mapping_of(project, "qwen-image-edit")["params"]["image_2"].get("required", False) is False
    )
    picture = Path(comfy_gateway.templates.__file__).parent / "qwen-image-edit" / "fixtures"
    image_1 = base64.b64encode((picture / "image_1.png").read_bytes()).decode()

    with Jobs(Config.load(project)) as jobs:
        job = jobs.run("qwen-image-edit", {"prompt": "Make image 1 blue.", "image_1": image_1})

    assert job.status == "success"
    prompt = submitted(fake_comfy)[-1]
    assert "8" not in prompt
    for encoder in ("10", "11"):
        assert "image2" not in prompt[encoder]["inputs"]
        assert prompt[encoder]["inputs"]["image1"] == ["9", 0]
