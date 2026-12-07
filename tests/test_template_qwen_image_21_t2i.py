"""The `qwen-image-21-t2i` Predefined Template: Qwen-Image 2.1, text in pictures."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted

NAME = "qwen-image-21-t2i"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def node(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    (found,) = [n["inputs"] for n in prompt.values() if n["class_type"] == class_type]
    return found


def test_qwen_image_21_is_listed_with_its_apache_licence(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["templates", "--task", "text2image", "--all"]) == ExitCode.OK
    (row,) = [
        r for r in lines(capsys.readouterr().out, "TEMPLATE") if r.startswith(f"TEMPLATE {NAME} ")
    ]
    assert "Apache-2.0" in fields(row)["description"]


def test_qwen_image_21_params_reach_the_encoder_latent_and_sampler(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, NAME)

    code = main(["setup", f"template:{NAME}"])

    assert code == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, NAME)
    first = submitted(fake_comfy)[0]
    assert node(first, "TextEncodeQwenImage21")["prompt"] == mapping["test"]["overrides"]["prompt"]
    latent = node(first, "EmptyLatentImage")
    assert (latent["width"], latent["height"]) == (1024, 1024)  # the standard level
    sampler = node(first, "KSampler")
    assert sampler["steps"] == 25  # a reference run keeps the default steps
    assert sampler["cfg"] == 1
    seeds = {node(p, "KSampler")["seed"] for p in submitted(fake_comfy)}
    assert len(seeds) == 2


def test_qwen_image_21_quick_level_runs_the_test_override_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, NAME)

    code = main(["setup", f"template:{NAME}", "--test", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    assert node(submitted(fake_comfy)[0], "KSampler")["steps"] == 8


def test_qwen_image_21_prompt_guide_follows_qwens_prompt_enhancer(
    project: Path, fake_comfy: FakeComfy
) -> None:
    install_models(fake_comfy, NAME)
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK

    guide = mapping_of(project, NAME)["prompt_guide"]
    assert "The image is a" in guide
    assert "double quotes" in guide
    assert "no negative prompt" in guide


def test_qwen_image_21_does_not_take_the_4b_qwen3_vl_encoder_for_its_8b_one(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    # The 4B encoder makes Qwen-Image 2.1 fail in the sampler (iv-studio GitHub #46).
    fake_comfy.add_model("diffusion_models/Qwen", "qwen_image_2.1_int8_convrot.safetensors")
    fake_comfy.add_model("vae", "qwen_image_2.1_vae_bf16.safetensors")
    fake_comfy.add_model("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors")

    main(["setup", f"template:{NAME}", "--test", "skip"])

    out = capsys.readouterr().out
    assert any("qwen3vl_8b_int8_convrot" in line for line in lines(out, "MISSING_MODEL")), out
