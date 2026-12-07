"""The `flux2-klein-9b-edit` Predefined Template: iv-studio's `flux2` family, edit mode."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi
from template_helpers import fields, install_models, lines, mapping_of, submitted

NAME = "flux2-klein-9b-edit"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, NAME)
    return project_dir


def nodes_of(prompt: dict[str, Any], class_type: str) -> dict[str, dict[str, Any]]:
    """The inputs of every node of this class in a submitted prompt, by node id."""
    return {i: n["inputs"] for i, n in prompt.items() if n["class_type"] == class_type}


def reference_chain(prompt: dict[str, Any], conditioning: list[Any]) -> list[str]:
    """The LoadImage ids whose latents a conditioning carries, first reference first.

    A ReferenceLatent whose reference was left out has lost its latent and only passes the
    conditioning through.
    """
    loads: list[str] = []
    node = prompt[conditioning[0]]
    while node["class_type"] == "ReferenceLatent":
        if "latent" not in node["inputs"]:
            node = prompt[node["inputs"]["conditioning"][0]]
            continue
        encode = prompt[node["inputs"]["latent"][0]]
        assert encode["class_type"] == "VAEEncode"
        scale = prompt[encode["inputs"]["pixels"][0]]
        assert scale["class_type"] == "ImageScaleToTotalPixels"
        assert scale["inputs"]["megapixels"] == 1
        loads.insert(0, scale["inputs"]["image"][0])
        node = prompt[node["inputs"]["conditioning"][0]]
    return loads


def guider(prompt: dict[str, Any]) -> dict[str, Any]:
    (inputs,) = nodes_of(prompt, "CFGGuider").values()
    return inputs


def test_flux2_klein_9b_edit_is_listed_for_image2image_naming_its_licence(
    fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus()

    code = main(["templates", "--task", "image2image"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    rows = {line.split()[1]: fields(line) for line in lines(out, "TEMPLATE")}
    assert "9B" in rows[NAME]["title"]
    assert "FLUX Non-Commercial" in rows[NAME]["description"]


def test_flux2_klein_9b_edit_test_run_sends_both_fixtures_on_positive_and_negative(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", f"template:{NAME}"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    loaded = nodes_of(first, "LoadImage")
    assert len(loaded) == 2
    assert len({n["image"] for n in loaded.values()}) == 2
    cfg = guider(first)
    positive = reference_chain(first, cfg["positive"])
    assert positive == reference_chain(first, cfg["negative"])
    assert sorted(positive) == sorted(loaded)
    assert cfg["cfg"] == 1


def test_flux2_klein_9b_edit_canvas_is_reference_1_scaled_to_1_mp(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}"]) == ExitCode.OK, capsys.readouterr().out

    first = submitted(fake_comfy)[0]
    ((size_id, size),) = nodes_of(first, "GetImageSize").items()
    (scheduler,) = nodes_of(first, "Flux2Scheduler").values()
    (latent,) = nodes_of(first, "EmptyFlux2LatentImage").values()
    for node in (scheduler, latent):
        assert (node["width"], node["height"]) == ([size_id, 0], [size_id, 1])
    scale = first[size["image"][0]]
    assert scale["inputs"]["image"][0] == reference_chain(first, guider(first)["positive"])[0]
    params = mapping_of(project, NAME)["params"]
    assert "width" not in params and "height" not in params


def test_flux2_klein_9b_edit_params_reach_their_binds_in_the_prompt_comfyui_receives(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}", "--test", "skip"]) == ExitCode.OK
    capsys.readouterr()
    mapping_file = project / "workflows" / NAME / "mapping.json"
    mapping = json.loads(mapping_file.read_text("utf-8"))
    mapping["test"]["overrides"] = {"prompt": "Make the box in image 1 red.", "steps": 6}
    mapping_file.write_text(json.dumps(mapping), "utf-8")

    code = main(["test", NAME, "--level", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    first, second = submitted(fake_comfy)[:2]
    assert [n["text"] for n in nodes_of(first, "CLIPTextEncode").values()] == [
        "Make the box in image 1 red."
    ]
    (scheduler,) = nodes_of(first, "Flux2Scheduler").values()
    assert scheduler["steps"] == 6
    (noise_1,) = nodes_of(first, "RandomNoise").values()
    (noise_2,) = nodes_of(second, "RandomNoise").values()
    assert noise_1["noise_seed"] != noise_2["noise_seed"]


def test_flux2_klein_9b_edit_standard_run_uses_its_4_default_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}"]) == ExitCode.OK, capsys.readouterr().out

    (scheduler,) = nodes_of(submitted(fake_comfy)[0], "Flux2Scheduler").values()
    assert scheduler["steps"] == 4


def test_flux2_klein_9b_edit_prompt_guide_carries_iv_studios_edit_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", f"template:{NAME}"]) == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, NAME)["prompt_guide"]
    assert '"image 1"' in guide and "image_1" in guide
    assert "sets the size" in guide
    assert "what stays" in guide
    assert "negative prompt" in guide
    assert "font" in guide


def test_flux2_klein_9b_edit_takes_up_to_6_references_each_reaching_both_conditionings_in_order(
    project: Path,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shipped = tmp_path / "shipped"
    shutil.copytree(templates.TEMPLATES_DIR, shipped, ignore=shutil.ignore_patterns("*.py*"))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", shipped)
    fixtures = shipped / NAME / "fixtures"
    for k in range(3, 7):
        shutil.copy(fixtures / f"image_{1 + k % 2}.png", fixtures / f"image_{k}.png")

    code = main(["setup", f"template:{NAME}"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    params = mapping_of(project, NAME)["params"]
    assert "image_7" not in params
    assert [params[f"image_{k}"].get("required", False) for k in (1, 2, 6)] == [True, False, False]
    cfg = guider(first)
    positive = reference_chain(first, cfg["positive"])
    assert positive == reference_chain(first, cfg["negative"])
    binds = [params[f"image_{k}"]["binds"] for k in range(1, 7)]
    assert [f"{load}.image" for load in positive] == [b[0]["to"] for b in binds]
