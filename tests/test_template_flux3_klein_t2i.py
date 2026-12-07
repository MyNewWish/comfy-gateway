"""The `flux3-klein-t2i` Predefined Template: FLUX.3 Klein text to image."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "flux3-klein-t2i")
    return project_dir


def only(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    """The inputs of the one node of this class in a submitted prompt."""
    found = [n["inputs"] for n in prompt.values() if n["class_type"] == class_type]
    assert len(found) == 1, (class_type, found)
    return found[0]


def test_flux3_klein_t2i_description_names_the_flux_kommunity_licence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["templates", "--all"]) == ExitCode.OK
    row = next(
        fields(line)
        for line in lines(capsys.readouterr().out, "TEMPLATE")
        if "flux3-klein-t2i" in line
    )
    assert "FLUX Kommunity License" in row["description"]


def test_flux3_klein_t2i_standard_run_sends_the_test_prompt_at_1024_and_15_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-t2i"]) == ExitCode.OK, capsys.readouterr().out

    first, second = submitted(fake_comfy)[:2]
    test_prompt = mapping_of(project, "flux3-klein-t2i")["test"]["overrides"]["prompt"]
    assert only(first, "CLIPTextEncode")["text"] == test_prompt
    assert only(first, "EmptyFlux2LatentImage") == {"width": 1024, "height": 1024, "batch_size": 1}
    sampler = only(first, "KSampler")
    # The reference run keeps the Template's 15 steps; the two runs use two seeds.
    assert sampler["steps"] == 15
    assert sampler["seed"] != only(second, "KSampler")["seed"]
    # iv-studio's flux3 defaults: CFG 1, er_sde, simple; the Flux 3 text encoder type.
    assert sampler["cfg"] == 1
    assert (sampler["sampler_name"], sampler["scheduler"]) == ("er_sde", "simple")
    assert only(first, "CLIPLoader")["type"] == "flux3"


def test_flux3_klein_t2i_quick_run_uses_the_test_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-t2i"]) == ExitCode.OK, capsys.readouterr().out
    count = len(submitted(fake_comfy))

    code = main(["test", "flux3-klein-t2i", "--level", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    prompt = submitted(fake_comfy)[count]
    assert only(prompt, "KSampler")["steps"] == 8
    assert only(prompt, "EmptyFlux2LatentImage")["width"] == 1024


def test_flux3_klein_t2i_prompt_guide_asks_for_a_full_caption_and_no_negative(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-t2i"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "flux3-klein-t2i")
    guide = mapping["prompt_guide"]
    assert "negative_prompt" not in mapping["params"]
    assert "no negative prompt" in guide
    assert "100 to 350 words" in guide
    # The test prompt follows the guide: a full caption that opens with the medium.
    assert mapping["test"]["overrides"]["prompt"].startswith("Studio photograph")
