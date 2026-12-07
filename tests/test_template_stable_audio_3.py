"""The `stable-audio-3` Predefined Template: sound effects and short ambient audio."""

from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "stable-audio-3")
    return project_dir


def test_stable_audio_3_is_listed_with_the_stable_audio_community_license(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["templates", "--task", "text2audio"]) == ExitCode.OK

    rows = {line.split()[1]: fields(line) for line in lines(capsys.readouterr().out, "TEMPLATE")}
    assert rows["stable-audio-3"]["label"] == "balanced"
    assert "Stable Audio Community License" in rows["stable-audio-3"]["description"]
    assert rows["ace-step-music"]["label"] == "fast"


def test_stable_audio_3_params_reach_the_description_length_and_seed(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:stable-audio-3"]) == ExitCode.OK, capsys.readouterr().out

    params = mapping_of(project, "stable-audio-3")["params"]
    assert (params["duration"]["min"], params["duration"]["max"]) == (1, 120)
    first = submitted(fake_comfy)[0]
    texts = [n["inputs"]["text"] for n in first.values() if n["class_type"] == "CLIPTextEncode"]
    assert any(text.startswith("Steady rain on a tin roof") for text in texts)
    (latent,) = (node for node in first.values() if node["class_type"] == "EmptyLatentAudio")
    assert latent["inputs"]["seconds"] == 30  # the standard level's audio length
    seeds = {
        node["inputs"]["seed"]
        for prompt in submitted(fake_comfy)[:2]
        for node in prompt.values()
        if node["class_type"] == "KSampler"
    }
    assert len(seeds) == 2


def test_stable_audio_3_prompt_guide_describes_a_sound_and_its_length(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:stable-audio-3"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "stable-audio-3")["prompt_guide"]
    assert "sound effect" in guide and "ambience" in guide
    assert "duration" in guide
