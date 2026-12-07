"""The `moss-t2i` Predefined Template: MOSS-Image text to image, with a real negative prompt."""

import json
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi
from template_helpers import fields, install_models, lines, mapping_of, submitted

DEFAULT_NEGATIVE = "worst quality, bad anatomy, watermark, jpeg artifact"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "moss-t2i")
    return project_dir


def inputs_of(prompt: dict[str, Any], class_type: str) -> list[dict[str, Any]]:
    """The inputs of every node of this class in a submitted prompt."""
    return [node["inputs"] for node in prompt.values() if node["class_type"] == class_type]


def texts_of(prompt: dict[str, Any]) -> set[str]:
    return {inputs["text"] for inputs in inputs_of(prompt, "CLIPTextEncode")}


def test_cg_templates_describes_moss_t2i_with_its_apache_licence(
    fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus()

    assert main(["templates", "--task", "text2image"]) == ExitCode.OK
    rows = [fields(line) for line in lines(capsys.readouterr().out, "TEMPLATE moss-t2i")]
    assert len(rows) == 1
    assert "MOSS-Image" in rows[0]["title"]
    assert "Apache-2.0" in rows[0]["description"]


def test_moss_t2i_standard_test_run_is_1024_square_at_25_steps_with_the_default_negative(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:moss-t2i"]) == ExitCode.OK, capsys.readouterr().out

    first = submitted(fake_comfy)[0]
    (latent,) = inputs_of(first, "EmptyFlux2LatentImage")
    assert (latent["width"], latent["height"]) == (1024, 1024)
    (sampler,) = inputs_of(first, "KSampler")
    assert (sampler["steps"], sampler["cfg"], sampler["sampler_name"]) == (25, 2.5, "er_sde")
    assert DEFAULT_NEGATIVE in texts_of(first)


def test_moss_t2i_quick_test_run_uses_fewer_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:moss-t2i", "--test", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    (sampler,) = inputs_of(submitted(fake_comfy)[0], "KSampler")
    assert sampler["steps"] < 25


def test_moss_t2i_prompt_negative_prompt_seed_and_steps_reach_their_binds(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:moss-t2i", "--test", "skip"]) == ExitCode.OK
    path = project / "workflows" / "moss-t2i" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    mapping["test"]["overrides"] = {
        "prompt": "a lighthouse on a cliff at dusk",
        "negative_prompt": "blurry, people",
        "seed": 7,
        "steps": 9,
    }
    path.write_text(json.dumps(mapping), "utf-8")
    capsys.readouterr()

    code = main(["test", "moss-t2i", "--level", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    first = submitted(fake_comfy)[0]
    assert texts_of(first) == {"a lighthouse on a cliff at dusk", "blurry, people"}
    (sampler,) = inputs_of(first, "KSampler")
    assert (sampler["seed"], sampler["steps"]) == (7, 9)


def test_moss_t2i_prompt_guide_carries_openmoss_prompting_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:moss-t2i", "--test", "skip"]) == ExitCode.OK

    mapping = mapping_of(project, "moss-t2i")
    guide = mapping["prompt_guide"]
    assert "negative_prompt" in guide
    assert "quote" in guide
    assert mapping["params"]["negative_prompt"]["default"] == DEFAULT_NEGATIVE
