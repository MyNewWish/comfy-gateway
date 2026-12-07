"""The `wan21-i2v-14b` Predefined Template: a start image animated at 16 fps."""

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
    install_models(fake_comfy, "wan21-i2v-14b")
    return project_dir


def node(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    """The inputs of the one node of this class in a submitted prompt."""
    (found,) = [n["inputs"] for n in prompt.values() if n["class_type"] == class_type]
    return found


def test_standard_test_run_sends_5_s_at_16_fps_768_long_side_and_6_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:wan21-i2v-14b"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "PASS")[0].startswith("PASS wan21-i2v-14b level=standard")
    first, second = submitted(fake_comfy)[:2]
    latent = node(first, "WanImageToVideo")
    # 480x832 kept in shape at 768 on the long side (443 down to a multiple of 16);
    # 5 s x 16 fps -> 81 frames (4k+1).
    assert (latent["width"], latent["height"], latent["length"]) == (432, 768, 81)
    sampler = node(first, "KSampler")
    assert sampler["steps"] == 6  # the distilled default, not the test override
    assert sampler["seed"] != node(second, "KSampler")["seed"]
    texts = [n["inputs"]["text"] for n in first.values() if n["class_type"] == "CLIPTextEncode"]
    assert any("red kite" in text for text in texts)


def test_quick_test_run_uses_the_small_test_overrides(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:wan21-i2v-14b", "--test", "quick"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    latent = node(first, "WanImageToVideo")
    # 1 s x 16 fps -> 17 frames (4k+1).
    assert (latent["width"], latent["height"], latent["length"]) == (288, 512, 17)
    assert node(first, "KSampler")["steps"] == 4


def test_the_start_image_fixture_is_uploaded_and_loaded(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:wan21-i2v-14b"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    fixtures = project / "fixtures" / "wan21-i2v-14b"
    assert sorted(p.name for p in fixtures.iterdir()) == ["image.png"]
    assert lines(out, "FIXTURE")
    assert fake_comfy.requests("/upload/image")
    loaded = node(submitted(fake_comfy)[0], "LoadImage")["image"]
    assert loaded != "example.png"


def test_prompt_guide_says_the_image_is_the_first_frame_at_16_fps(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:wan21-i2v-14b"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "wan21-i2v-14b")["prompt_guide"]
    assert "first frame" in guide
    assert "16 fps" in guide
