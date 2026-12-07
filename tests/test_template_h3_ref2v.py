"""The `h3-ref2v` Predefined Template: MiniMax H3 reference to video with sound, cut from
iv-studio's grouped H3 graph (Reference to video, ref2va) and rewritten to core nodes."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models, mapping_of, submitted

REFERENCES = [f"image_{k}" for k in range(1, 10)]
"""MiniMaxH3ReferenceToVideo's `ref_images` autogrow takes at most 9 pictures."""


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "h3-ref2v")
    return project_dir


def bound(prompt: dict[str, Any], mapping: dict[str, Any], param: str) -> list[Any]:
    """The values the prompt holds at each of the Param's Binds."""
    values: list[Any] = []
    for bind in mapping["params"][param]["binds"]:
        node, field = bind["to"].split(".", 1)
        values.append(prompt[node]["inputs"][field])
    return values


def reference_inputs(prompt: dict[str, Any]) -> dict[str, Any]:
    """The `ref_images.*` inputs of the prompt's MiniMaxH3ReferenceToVideo node."""
    (node,) = [n for n in prompt.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo"]
    return {k: v for k, v in node["inputs"].items() if k.startswith("ref_images.")}


def test_h3_ref2v_takes_up_to_nine_references_and_only_the_first_is_required(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-ref2v"]) == ExitCode.OK, capsys.readouterr().out

    params = mapping_of(project, "h3-ref2v")["params"]
    assert [p for p in params if p.startswith("image_")] == REFERENCES
    assert [params[p].get("required", False) for p in REFERENCES] == [True] + [False] * 8
    assert all(params[p]["type"] == "image" for p in REFERENCES)


def test_h3_ref2v_standard_test_run_sends_two_reference_fixtures_and_prunes_the_rest(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-ref2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-ref2v")

    fixtures = project / "fixtures" / "h3-ref2v"
    assert sorted(p.stem for p in fixtures.iterdir()) == ["image_1", "image_2"]
    first, second = submitted(fake_comfy)[:2]
    # <Picture 1> and <Picture 2> are the first two references, each its own upload.
    (picture_1,) = bound(first, mapping, "image_1")
    (picture_2,) = bound(first, mapping, "image_2")
    assert picture_1 != picture_2
    refs = reference_inputs(first)
    assert sorted(refs) == ["ref_images.ref_image_0", "ref_images.ref_image_1"]
    assert first[refs["ref_images.ref_image_0"][0]]["inputs"]["image"] == picture_1
    assert first[refs["ref_images.ref_image_1"][0]]["inputs"]["image"] == picture_2
    assert sum(n["class_type"] == "LoadImage" for n in first.values()) == 2

    assert bound(first, mapping, "prompt") == [mapping["test"]["overrides"]["prompt"]]
    # 864x480 (iv-studio's 0.4 MP 16:9) scaled to 768 on the long side, on a 32 px grid.
    assert (bound(first, mapping, "width"), bound(first, mapping, "height")) == ([768], [416])
    # 5 s at 24 fps = 120 frames, nearest on H3's 17k+5 grid is 124.
    assert bound(first, mapping, "frames") == [124]
    # A reference run keeps iv-studio's default 8 steps, not the test override.
    assert bound(first, mapping, "steps") == [8]
    assert bound(first, mapping, "seed") != bound(second, mapping, "seed")


def test_h3_ref2v_quick_test_run_is_one_second_small_and_four_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-ref2v"]) == ExitCode.OK, capsys.readouterr().out
    mapping = mapping_of(project, "h3-ref2v")
    before = len(submitted(fake_comfy))

    assert main(["test", "h3-ref2v", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out

    quick = submitted(fake_comfy)[before]
    assert (bound(quick, mapping, "width"), bound(quick, mapping, "height")) == ([448], [256])
    # 1 s at 24 fps = 24 frames, nearest on 17k+5 is 22.
    assert bound(quick, mapping, "frames") == [22]
    assert bound(quick, mapping, "steps") == [4]
    assert sorted(reference_inputs(quick)) == ["ref_images.ref_image_0", "ref_images.ref_image_1"]


def test_h3_ref2v_prompt_guide_carries_h3s_reference_mode_fields_and_picture_tags(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-ref2v"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "h3-ref2v")
    guide = mapping["prompt_guide"]
    for field in (
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ):
        assert field in guide
    assert "<Picture 1>" in guide and "image_1" in guide
    override = mapping["test"]["overrides"]["prompt"]
    assert "<Picture 1>" in override and "<Picture 2>" in override
