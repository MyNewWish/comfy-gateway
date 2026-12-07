"""The `h3-flf2v` Predefined Template: MiniMax H3 from a start image to an end image, with
sound, cut from iv-studio's grouped H3 graph and rewritten to core nodes."""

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
    install_models(fake_comfy, "h3-flf2v")
    return project_dir


def bound(prompt: dict[str, Any], mapping: dict[str, Any], param: str) -> list[Any]:
    """The values the prompt holds at each of the Param's Binds."""
    values: list[Any] = []
    for bind in mapping["params"][param]["binds"]:
        node, field = bind["to"].split(".", 1)
        values.append(prompt[node]["inputs"][field])
    return values


def h3_node(prompt: dict[str, Any]) -> dict[str, Any]:
    return next(n for n in prompt.values() if n["class_type"] == "MiniMaxH3ImageToVideo")


def test_h3_flf2v_test_run_sends_its_start_and_end_fixtures_to_h3s_frames(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-flf2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-flf2v")

    fixtures = project / "fixtures" / "h3-flf2v"
    assert sorted(p.stem for p in fixtures.iterdir()) == ["image_1", "image_2"]
    first = submitted(fake_comfy)[0]
    [start] = bound(first, mapping, "image_1")
    [end] = bound(first, mapping, "image_2")
    assert start != end
    h3 = h3_node(first)["inputs"]
    assert first[h3["first_frame"][0]]["inputs"]["image"] == start
    assert first[h3["last_frame"][0]]["inputs"]["image"] == end


def test_h3_flf2v_standard_test_run_reaches_the_binds_at_768_px_5_s_and_8_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-flf2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-flf2v")

    first, second = submitted(fake_comfy)[:2]
    assert bound(first, mapping, "prompt") == [mapping["test"]["overrides"]["prompt"]]
    # 864x480 (iv-studio's 0.4 MP 16:9) scaled to 768 on the long side, on a 32 px grid.
    assert (bound(first, mapping, "width"), bound(first, mapping, "height")) == ([768], [416])
    # 5 s at 24 fps = 120 frames, nearest on H3's 17k+5 grid is 124.
    assert bound(first, mapping, "frames") == [124]
    # A reference run keeps iv-studio's default 8 steps, not the test override.
    assert bound(first, mapping, "steps") == [8]
    assert bound(first, mapping, "seed") != bound(second, mapping, "seed")


def test_h3_flf2v_quick_test_run_is_one_second_small_and_four_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-flf2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-flf2v")
    before = len(submitted(fake_comfy))

    assert main(["test", "h3-flf2v", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out

    quick = submitted(fake_comfy)[before]
    assert (bound(quick, mapping, "width"), bound(quick, mapping, "height")) == ([448], [256])
    # 1 s at 24 fps = 24 frames, nearest on 17k+5 is 22.
    assert bound(quick, mapping, "frames") == [22]
    assert bound(quick, mapping, "steps") == [4]


def test_h3_flf2v_without_an_end_image_animates_from_the_start_image_alone(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-flf2v"]) == ExitCode.OK, capsys.readouterr().out

    (project / "fixtures" / "h3-flf2v" / "image_2.png").unlink()
    before = len(submitted(fake_comfy))
    assert main(["test", "h3-flf2v", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out

    quick = submitted(fake_comfy)[before]
    h3 = h3_node(quick)["inputs"]
    assert "first_frame" in h3
    assert "last_frame" not in h3
    assert sum(n["class_type"] == "LoadImage" for n in quick.values()) == 1


def test_h3_flf2v_prompt_guide_carries_h3s_frames_mode_alignment_line(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-flf2v"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "h3-flf2v")
    guide = mapping["prompt_guide"]
    assert "image_1" in guide and "image_2" in guide
    assert "How the reference pictures align with the target video" in guide
    assert "is fully referenced" in guide
    for field in ("overall_soundscape:", "non_diegetic_music:"):
        assert field in guide
    assert mapping["test"]["overrides"]["prompt"].startswith(
        "How the reference pictures align with the target video"
    )
