"""The `music3` Predefined Template: MiniMax Music-3 songs from a style caption and lyrics."""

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
    install_models(fake_comfy, "music3")
    return project_dir


def _inputs_of(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    """The inputs of the one node of this class in a submitted prompt."""
    (node,) = [n for n in prompt.values() if n["class_type"] == class_type]
    return node["inputs"]


def test_music3_standard_test_run_makes_a_30_second_song_from_its_caption_and_lyrics(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:music3"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "PASS")
    first, second = submitted(fake_comfy)[:2]
    overrides = mapping_of(project, "music3")["test"]["overrides"]
    encode = _inputs_of(first, "MiniMaxMusic3TextEncode")
    assert encode["caption"] == overrides["prompt"]
    assert encode["lyrics"] == overrides["lyrics"]
    # The standard audio level asks for 30 s: the cap on the song the encoder plans. The latent
    # takes the planned length from the encoder, as iv-studio and ComfyUI's template wire it, and
    # the test lyrics are long enough that the cap decides it.
    assert encode["max_duration"] == 30
    assert _inputs_of(first, "EmptyMiniMaxMusic3LatentAudio")["seconds"] == ["4", 1]
    # One seed drives both the song's plan and the DiT's noise, and the second run changes it.
    sampler = _inputs_of(first, "KSampler")
    assert encode["seed"] == sampler["seed"]
    assert _inputs_of(second, "KSampler")["seed"] != sampler["seed"]
    assert sampler["steps"] == 30


def test_music3_quick_test_run_uses_fewer_steps_and_a_5_second_song(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:music3", "--test", "quick"]) == ExitCode.OK, (
        capsys.readouterr().out
    )

    first = submitted(fake_comfy)[0]
    assert _inputs_of(first, "MiniMaxMusic3TextEncode")["max_duration"] == 5
    assert _inputs_of(first, "KSampler")["steps"] < 30


def test_music3_decodes_in_tiles_so_a_16_gb_gpu_can_decode_long_songs(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:music3"]) == ExitCode.OK, capsys.readouterr().out

    classes = {n["class_type"] for n in submitted(fake_comfy)[0].values()}
    assert "VAEDecodeAudioTiled" in classes
    assert "VAEDecodeAudio" not in classes


def test_music3_prompt_guide_explains_caption_lyrics_and_length(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:music3"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "music3")
    assert {"prompt", "lyrics", "duration", "seed"} <= set(mapping["params"])
    guide = mapping["prompt_guide"]
    assert "[Verse]" in guide and "[Chorus]" in guide
    assert "duration" in guide


def test_cg_templates_names_the_music3_licence(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["templates", "--task", "text2audio"]) == ExitCode.OK
    (row,) = [line for line in lines(capsys.readouterr().out, "TEMPLATE") if " music3 " in line]
    assert "MiniMax-Music3" in row
    assert "$20M" in row
