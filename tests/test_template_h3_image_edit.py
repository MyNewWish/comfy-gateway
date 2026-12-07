"""The `h3-image-edit` Predefined Template: MiniMax H3 Image edit with up to 16 references."""

import shutil
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import install_models, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "h3-image-edit")
    return project_dir


def _nodes(prompt: dict[str, Any], class_type: str) -> list[dict[str, Any]]:
    return [n for n in prompt.values() if n["class_type"] == class_type]


def _conditioning(prompt: dict[str, Any]) -> dict[str, Any]:
    (node,) = _nodes(prompt, "MiniMaxH3ImageConditioning")
    return node["inputs"]


def test_h3_image_edit_test_run_sends_its_two_reference_fixtures_and_leaves_the_other_14_out(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:h3-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    loaded = [n["inputs"]["image"] for n in _nodes(first, "LoadImage")]
    assert len(loaded) == 2 and loaded[0] != loaded[1]
    references = sorted(k for k in _conditioning(first) if k.startswith("images."))
    assert references == ["images.image_1", "images.image_2"]


def test_h3_image_edit_canvas_is_reference_1_scaled_to_4_mp(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-image-edit"]) == ExitCode.OK, capsys.readouterr().out

    first = submitted(fake_comfy)[0]
    cond = _conditioning(first)
    ((size_id, size),) = [(i, n) for i, n in first.items() if n["class_type"] == "GetImageSize"]
    assert (cond["width"], cond["height"]) == ([size_id, 0], [size_id, 1])
    assert size["inputs"]["image"] == cond["images.image_1"]
    params = mapping_of(project, "h3-image-edit")["params"]
    assert "width" not in params and "height" not in params and "batch_size" not in params


@pytest.mark.parametrize(("level", "steps"), [("quick", 4), ("standard", 6)])
def test_h3_image_edit_test_runs_send_the_prompt_with_the_levels_steps_and_a_new_seed(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str], level: str, steps: int
) -> None:
    code = main(["setup", "template:h3-image-edit", "--test", level])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first, second = submitted(fake_comfy)[:2]
    (sampler,) = _nodes(first, "KSampler")
    assert str(_conditioning(first)["prompt"]).startswith(
        "<Subject 1> is the grey box in <Picture 1>."
    )
    assert (sampler["inputs"]["steps"], sampler["inputs"]["cfg"]) == (steps, 1)
    assert sampler["inputs"]["seed"] != _nodes(second, "KSampler")[0]["inputs"]["seed"]


def test_h3_image_edit_prompt_guide_carries_iv_studios_edit_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:h3-image-edit"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "h3-image-edit")["prompt_guide"]
    assert "<Picture 1>" in guide and "<Subject N>" in guide
    assert '"The target image"' in guide
    assert '"<Subject N> is fully preserved."' in guide
    assert "never a command" in guide
    assert "no negative prompt" in guide


def test_h3_image_edit_takes_up_to_16_references_each_reaching_the_conditioning_in_order(
    project: Path,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shipped = tmp_path / "shipped"
    shutil.copytree(templates.TEMPLATES_DIR, shipped, ignore=shutil.ignore_patterns("*.py*"))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", shipped)
    fixtures = shipped / "h3-image-edit" / "fixtures"
    for k in range(3, 17):
        shutil.copy(fixtures / f"image_{1 + k % 2}.png", fixtures / f"image_{k}.png")

    code = main(["setup", "template:h3-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    params = mapping_of(project, "h3-image-edit")["params"]
    assert "image_17" not in params
    assert [params[f"image_{k}"].get("required", False) for k in (1, 2, 16)] == [True, False, False]
    cond = _conditioning(first)
    for k in range(1, 17):
        scaled = first[cond[f"images.image_{k}"][0]]
        assert scaled["class_type"] == "ImageScaleToTotalPixels"
        assert scaled["inputs"]["megapixels"] == 4
        (bind,) = params[f"image_{k}"]["binds"]
        assert bind["to"] == f"{scaled['inputs']['image'][0]}.image"
