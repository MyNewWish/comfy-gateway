"""The `sdxl-t2i` Predefined Template: SDXL base, one checkpoint, CFG with a negative prompt."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "sdxl-t2i")
    return project_dir


def _nodes(prompt: dict[str, Any], class_type: str) -> list[dict[str, Any]]:
    return [node["inputs"] for node in prompt.values() if node["class_type"] == class_type]


def test_sdxl_t2i_params_reach_their_binds(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:sdxl-t2i"]) == ExitCode.OK, capsys.readouterr().out

    overrides = mapping_of(project, "sdxl-t2i")["test"]["overrides"]
    prompt = submitted(fake_comfy)[0]
    texts = {inputs["text"] for inputs in _nodes(prompt, "CLIPTextEncode")}
    assert texts == {overrides["prompt"], overrides["negative_prompt"]}
    (latent,) = _nodes(prompt, "EmptyLatentImage")
    # The standard level renders exactly 1024x1024.
    assert (latent["width"], latent["height"]) == (1024, 1024)
    (sampler,) = _nodes(prompt, "KSampler")
    # iv-studio's SDXL settings: 30 steps, CFG 6, dpmpp_2m with karras.
    assert (sampler["steps"], sampler["cfg"]) == (30, 6)
    assert (sampler["sampler_name"], sampler["scheduler"]) == ("dpmpp_2m", "karras")


def test_sdxl_t2i_quick_level_takes_fewer_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:sdxl-t2i", "--test", "quick"]) == ExitCode.OK, (
        capsys.readouterr().out
    )

    (sampler,) = _nodes(submitted(fake_comfy)[0], "KSampler")
    assert sampler["steps"] < 30


def test_sdxl_t2i_prompt_guide_carries_iv_studios_sdxl_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:sdxl-t2i"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "sdxl-t2i")
    guide = mapping["prompt_guide"]
    assert "75 tokens" in guide
    assert "comma" in guide.lower()
    assert "negative_prompt" in guide
    assert mapping["params"]["negative_prompt"]["default"] == (
        "blurry, low quality, worst quality, watermark, text, deformed hands"
    )
