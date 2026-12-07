"""The `h3-image-t2i` Predefined Template: MiniMax H3 Image, 4 to 16 MP, one picture a run."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models, lines, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "h3-image-t2i")
    return project_dir


def _inputs(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    (node,) = [n for n in prompt.values() if n["class_type"] == class_type]
    return node["inputs"]


def _conditioning(prompt: dict[str, Any]) -> dict[str, Any]:
    return _inputs(prompt, "MiniMaxH3ImageConditioning")


def _sampler(prompt: dict[str, Any]) -> dict[str, Any]:
    return _inputs(prompt, "KSampler")


def test_h3_image_t2i_size_stays_within_4_to_16_mp_and_has_no_batch(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-image-t2i"]) == ExitCode.OK, capsys.readouterr().out

    params = mapping_of(project, "h3-image-t2i")["params"]
    width, height = params["width"], params["height"]
    assert width["min"] * height["min"] == 2048 * 2048  # 4 MP, the model's floor
    assert width["max"] * height["max"] == 4096 * 4096  # 16 MP
    assert "batch_size" not in params


def test_h3_image_t2i_quick_test_run_sends_its_params_to_the_conditioning_and_sampler(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:h3-image-t2i", "--test", "quick"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first, second = submitted(fake_comfy)[:2]
    cond, sampler = _conditioning(first), _sampler(first)
    assert str(cond["prompt"]).startswith("A naturalistic photograph of a red apple")
    # Quick asks for about 1K on the long side; the 4 MP floor keeps it at 2048x2048.
    assert (cond["width"], cond["height"]) == (2048, 2048)
    assert (sampler["steps"], sampler["cfg"]) == (4, 1)
    assert sampler["seed"] != _sampler(second)["seed"]


def test_h3_image_t2i_standard_test_run_is_4_mp_at_the_default_6_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:h3-image-t2i"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "READY")
    first = submitted(fake_comfy)[0]
    assert (_conditioning(first)["width"], _conditioning(first)["height"]) == (2048, 2048)
    assert _sampler(first)["steps"] == 6


def test_h3_image_t2i_prompt_guide_carries_iv_studios_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-image-t2i"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "h3-image-t2i")["prompt_guide"]
    assert "plain English" in guide
    assert "quotes" in guide
    assert "no negative prompt" in guide
