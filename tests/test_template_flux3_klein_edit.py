"""The `flux3-klein-edit` Predefined Template: FLUX.3 Klein edit with up to six references."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted

REFERENCES = [f"image_{k}" for k in range(1, 7)]
"""iv-studio lets FLUX.3 Klein edit with at most six reference pictures."""


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "flux3-klein-edit")
    return project_dir


def only(prompt: dict[str, Any], class_type: str) -> dict[str, Any]:
    """The inputs of the one node of this class in a submitted prompt."""
    found = [n["inputs"] for n in prompt.values() if n["class_type"] == class_type]
    assert len(found) == 1, (class_type, found)
    return found[0]


def reference_images(prompt: dict[str, Any]) -> dict[str, str]:
    """The uploaded image each `images.*` input of ReferenceMultiLatent loads."""
    inputs = only(prompt, "ReferenceMultiLatent")
    return {
        key: prompt[link[0]]["inputs"]["image"]
        for key, link in inputs.items()
        if key.startswith("images.")
    }


def test_flux3_klein_edit_description_names_the_flux_kommunity_licence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["templates", "--all"]) == ExitCode.OK
    row = next(
        fields(line)
        for line in lines(capsys.readouterr().out, "TEMPLATE")
        if "flux3-klein-edit" in line
    )
    assert "FLUX Kommunity License" in row["description"]


def test_flux3_klein_edit_takes_up_to_six_references_and_only_the_first_is_required(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-edit"]) == ExitCode.OK, capsys.readouterr().out

    params = mapping_of(project, "flux3-klein-edit")["params"]
    assert [p for p in params if p.startswith("image_")] == REFERENCES
    assert [params[p].get("required", False) for p in REFERENCES] == [True] + [False] * 5
    assert all(params[p]["type"] == "image" for p in REFERENCES)
    # The output size follows image 1, so there is no width or height.
    assert "width" not in params and "height" not in params


def test_flux3_klein_edit_standard_run_sends_two_references_and_prunes_the_rest(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-edit"]) == ExitCode.OK, capsys.readouterr().out

    fixtures = project / "fixtures" / "flux3-klein-edit"
    assert sorted(p.stem for p in fixtures.iterdir()) == ["image_1", "image_2"]
    first, second = submitted(fake_comfy)[:2]
    refs = reference_images(first)
    assert sorted(refs) == ["images.image0", "images.image1"]
    assert refs["images.image0"] != refs["images.image1"]
    assert sum(n["class_type"] == "LoadImage" for n in first.values()) == 2

    mapping = mapping_of(project, "flux3-klein-edit")
    assert only(first, "CLIPTextEncode")["text"] == mapping["test"]["overrides"]["prompt"]
    sampler = only(first, "KSampler")
    # The reference run keeps iv-studio's 16 edit steps; the two runs use two seeds.
    assert sampler["steps"] == 16
    assert sampler["seed"] != only(second, "KSampler")["seed"]
    assert sampler["cfg"] == 1
    assert (sampler["sampler_name"], sampler["scheduler"]) == ("er_sde", "simple")
    # The latent is ReferenceMultiLatent's: image 1 resized to about 1 megapixel.
    edit = only(first, "ReferenceMultiLatent")
    assert (edit["resolution"], edit["resolution.megapixels"]) == ("resize", 1)
    assert sampler["latent_image"][1] == 2


def test_flux3_klein_edit_quick_run_uses_the_test_steps(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-edit"]) == ExitCode.OK, capsys.readouterr().out
    count = len(submitted(fake_comfy))

    code = main(["test", "flux3-klein-edit", "--level", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    prompt = submitted(fake_comfy)[count]
    assert only(prompt, "KSampler")["steps"] == 8
    assert sorted(reference_images(prompt)) == ["images.image0", "images.image1"]


def test_flux3_klein_edit_prompt_guide_names_the_pictures_and_asks_for_a_keep_clause(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "template:flux3-klein-edit"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "flux3-klein-edit")
    guide = mapping["prompt_guide"]
    assert "negative_prompt" not in mapping["params"]
    assert '"image 1"' in guide and "image_1" in guide
    assert "50 to 150 words" in guide
    assert "stays unchanged" in guide
    override = mapping["test"]["overrides"]["prompt"]
    assert "image 1" in override and "image 2" in override
