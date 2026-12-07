"""The `qwen-image-21-edit` Predefined Template: Qwen-Image 2.1 with up to three references."""

import base64
from pathlib import Path
from typing import Any

import pytest

import comfy_gateway.templates
from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.jobs import Jobs
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted

NAME = "qwen-image-21-edit"
TEMPLATES = Path(comfy_gateway.templates.__file__).parent


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def node_id(prompt: dict[str, Any], class_type: str) -> str:
    (found,) = [nid for nid, n in prompt.items() if n["class_type"] == class_type]
    return found


def node(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    return prompt[node_id(prompt, class_type)]["inputs"]


def test_qwen_image_21_edit_is_listed_for_image2image_with_its_apache_licence(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["templates", "--task", "image2image", "--all"]) == ExitCode.OK
    (row,) = [
        r for r in lines(capsys.readouterr().out, "TEMPLATE") if r.startswith(f"TEMPLATE {NAME} ")
    ]
    assert "Apache-2.0" in fields(row)["description"]


def test_qwen_image_21_edit_takes_one_required_and_two_optional_references(
    project: Path, fake_comfy: FakeComfy
) -> None:
    install_models(fake_comfy, NAME)
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK

    params = mapping_of(project, NAME)["params"]
    references = {name: p for name, p in params.items() if p["type"] == "image"}
    assert sorted(references) == ["image_1", "image_2", "image_3"]
    required = {name for name, p in references.items() if p.get("required", False)}
    assert required == {"image_1"}


def test_qwen_image_21_edit_test_run_sends_two_references_and_prunes_the_third(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, NAME)

    code = main(["setup", f"template:{NAME}"])

    assert code == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, NAME)
    assert len(fake_comfy.requests("/upload/image")) == 2
    first = submitted(fake_comfy)[0]
    encoder = node(first, "TextEncodeQwenImage21")
    assert encoder["prompt"] == mapping["test"]["overrides"]["prompt"]
    loaders = {
        nid: n["inputs"]["image"] for nid, n in first.items() if n["class_type"] == "LoadImage"
    }
    assert len(set(loaders.values())) == 2
    assert {encoder["images.image_1"][0], encoder["images.image_2"][0]} == set(loaders)
    assert "images.image_3" not in encoder
    sampler = node(first, "KSampler")
    # the edit's latent is the encoder's, in the first reference's shape
    assert sampler["latent_image"] == [node_id(first, "TextEncodeQwenImage21"), 2]
    assert sampler["steps"] == 25  # a reference run keeps the default steps
    assert sampler["cfg"] == 1
    seeds = {node(p, "KSampler")["seed"] for p in submitted(fake_comfy)}
    assert len(seeds) == 2


def test_qwen_image_21_edit_job_with_three_references_feeds_each_to_the_encoder(
    project: Path, fake_comfy: FakeComfy
) -> None:
    install_models(fake_comfy, NAME)
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK
    pictures = [
        TEMPLATES / NAME / "fixtures" / "image_1.png",
        TEMPLATES / NAME / "fixtures" / "image_2.png",
        TEMPLATES.parent / "fixtures" / "image.png",
    ]
    request = {
        f"image_{k}": base64.b64encode(p.read_bytes()).decode()
        for k, p in enumerate(pictures, start=1)
    }

    with Jobs(Config.load(project)) as jobs:
        job = jobs.run(NAME, {"prompt": "Put the hat from <image3> on <image1>.", **request})

    assert job.status == "success"
    prompt = submitted(fake_comfy)[-1]
    encoder = node(prompt, "TextEncodeQwenImage21")
    fed = [prompt[encoder[f"images.image_{k}"][0]]["inputs"]["image"] for k in (1, 2, 3)]
    assert len(set(fed)) == 3


def test_qwen_image_21_edit_quick_level_runs_the_test_override_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, NAME)

    code = main(["setup", f"template:{NAME}", "--test", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert node(submitted(fake_comfy)[0], "KSampler")["steps"] == 8


def test_qwen_image_21_edit_prompt_guide_names_references_as_qwen_does(
    project: Path, fake_comfy: FakeComfy
) -> None:
    install_models(fake_comfy, NAME)
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK

    mapping = mapping_of(project, NAME)
    guide = mapping["prompt_guide"]
    assert "<image1>" in guide and "<image3>" in guide
    assert "the first image" in guide  # named as what not to write
    assert "unchanged" in guide
    assert "<image2>" in mapping["test"]["overrides"]["prompt"]
