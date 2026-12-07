"""The `h3-t2v` Predefined Template: MiniMax H3 text to video with sound, cut from
iv-studio's grouped H3 graph and rewritten to core nodes."""

from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import bound, install_models, mapping_of, submitted


@pytest.fixture
def project(project: Path, fake_comfy: FakeComfy) -> Path:
    install_models(fake_comfy, "h3-t2v")
    return project


def test_h3_t2v_standard_test_run_reaches_the_binds_at_768_px_5_s_and_8_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-t2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-t2v")

    first, second = submitted(fake_comfy)[:2]
    assert bound(first, mapping, "prompt") == [mapping["test"]["overrides"]["prompt"]]
    # 864x480 (iv-studio's 0.4 MP 16:9) scaled to 768 on the long side, on a 32 px grid.
    assert (bound(first, mapping, "width"), bound(first, mapping, "height")) == ([768], [416])
    # 5 s at 24 fps = 120 frames, nearest on H3's 17k+5 grid is 124.
    assert bound(first, mapping, "frames") == [124]
    # A reference run keeps iv-studio's default 8 steps, not the test override.
    assert bound(first, mapping, "steps") == [8]
    assert bound(first, mapping, "seed") != bound(second, mapping, "seed")


def test_h3_t2v_quick_test_run_is_one_second_small_and_four_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-t2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-t2v")
    before = len(submitted(fake_comfy))

    assert main(["test", "h3-t2v", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out

    quick = submitted(fake_comfy)[before]
    assert (bound(quick, mapping, "width"), bound(quick, mapping, "height")) == ([448], [256])
    # 1 s at 24 fps = 24 frames, nearest on 17k+5 is 22.
    assert bound(quick, mapping, "frames") == [22]
    assert bound(quick, mapping, "steps") == [4]


def test_h3_t2v_prompt_guide_carries_h3s_text_mode_fields(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-t2v"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "h3-t2v")["prompt_guide"]
    for field in (
        "integrated_multimodal_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ):
        assert field in guide
