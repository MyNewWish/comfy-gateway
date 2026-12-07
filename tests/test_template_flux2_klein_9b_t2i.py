"""The `flux2-klein-9b-t2i` Predefined Template: iv-studio's `flux2` family, generate mode."""

import json
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi
from template_helpers import fields, install_models, lines, mapping_of, submitted

NAME = "flux2-klein-9b-t2i"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, NAME)
    return project_dir


def inputs_of(prompt: dict[str, Any], class_type: str) -> list[dict[str, Any]]:
    """The inputs of every node of this class in a submitted prompt."""
    return [node["inputs"] for node in prompt.values() if node["class_type"] == class_type]


def test_flux2_klein_9b_is_listed_for_text2image_next_to_the_4b_naming_its_licence(
    fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus()

    code = main(["templates", "--task", "text2image"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    rows = {line.split()[1]: fields(line) for line in lines(out, "TEMPLATE")}
    assert "flux2-klein-txt2img" in rows
    assert "9B" in rows[NAME]["title"]
    assert "FLUX Non-Commercial" in rows[NAME]["description"]


def test_flux2_klein_9b_params_reach_their_binds_in_the_prompt_comfyui_receives(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK
    capsys.readouterr()
    mapping_file = project / "workflows" / NAME / "mapping.json"
    mapping = json.loads(mapping_file.read_text("utf-8"))
    mapping["test"]["overrides"] = {"prompt": "a lighthouse at dusk", "steps": 6}
    mapping_file.write_text(json.dumps(mapping), "utf-8")

    code = main(["test", NAME, "--level", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    first, second = submitted(fake_comfy)[:2]
    assert [n["text"] for n in inputs_of(first, "CLIPTextEncode")] == ["a lighthouse at dusk"]
    [latent] = inputs_of(first, "EmptyFlux2LatentImage")
    [scheduler] = inputs_of(first, "Flux2Scheduler")
    assert (latent["width"], latent["height"]) == (1024, 1024)
    assert (scheduler["width"], scheduler["height"], scheduler["steps"]) == (1024, 1024, 6)
    [noise_1] = inputs_of(first, "RandomNoise")
    [noise_2] = inputs_of(second, "RandomNoise")
    assert noise_1["noise_seed"] != noise_2["noise_seed"]
    [unet] = inputs_of(first, "UNETLoader")
    assert "flux-2-klein-9b-fp8" in unet["unet_name"]


def test_flux2_klein_9b_standard_run_is_1024_square_at_its_4_default_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}"]) == ExitCode.OK, capsys.readouterr().out

    [scheduler] = inputs_of(submitted(fake_comfy)[0], "Flux2Scheduler")
    assert (scheduler["width"], scheduler["height"], scheduler["steps"]) == (1024, 1024, 4)


def test_flux2_klein_9b_prompt_guide_carries_iv_studios_flux2_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, NAME)["prompt_guide"]
    assert "negative prompt" in guide
    assert "quotes" in guide
