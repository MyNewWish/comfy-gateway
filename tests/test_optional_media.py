"""Optional media Params: an edit Template takes up to N references, and a reference the
client leaves out removes its loader node (and the inputs linked to it) from the prompt."""

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy

QWEN_EDIT = [
    ("diffusion_models", "qwen_image_edit_2509_fp8_e4m3fn.safetensors"),
    ("loras", "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
    ("text_encoders", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    ("vae", "qwen_image_vae.safetensors"),
]
# In qwen-image-edit's graph: LoadImage 7 (image_1) feeds the scaler 9, which feeds both
# text encoders (10, 11: optional `image1`) and the VAEEncode 12 (required `pixels`);
# LoadImage 8 (image_2) feeds only the encoders' optional `image2`.
IMAGE_2_NODE = "8"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    for folder, filename in QWEN_EDIT:
        fake_comfy.add_model(folder, filename)
    return project_dir


@pytest.fixture
def shipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the shipped Predefined Templates, editable by the test."""
    folder = tmp_path / "shipped"
    shutil.copytree(templates.TEMPLATES_DIR, folder, ignore=shutil.ignore_patterns("*.py*"))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", folder)
    return folder


def make_optional(shipped: Path, param: str, *, keep_fixture: bool = False) -> None:
    path = shipped / "qwen-image-edit" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    mapping["params"][param]["required"] = False
    path.write_text(json.dumps(mapping), "utf-8")
    if not keep_fixture:
        for fixture in (shipped / "qwen-image-edit" / "fixtures").glob(f"{param}.*"):
            fixture.unlink()


def submitted(fake_comfy: FakeComfy) -> list[dict[str, Any]]:
    return [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]


def links_to(prompt: dict[str, Any], node: str) -> list[str]:
    return [
        f"{node_id}.{key}"
        for node_id, item in prompt.items()
        for key, value in item["inputs"].items()
        if isinstance(value, list) and value and value[0] == node
    ]


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def test_an_optional_reference_without_a_fixture_is_left_out_of_the_test_run_prompt(
    project: Path, shipped: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    make_optional(shipped, "image_2")

    code = main(["setup", "template:qwen-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    first = submitted(fake_comfy)[0]
    assert IMAGE_2_NODE not in first
    assert links_to(first, IMAGE_2_NODE) == []
    # The rest of the graph is intact: image 1 still reaches both encoders and the sampler.
    assert first["10"]["inputs"]["image1"] == ["9", 0]
    assert first["12"]["inputs"]["pixels"] == ["9", 0]
    assert len(fake_comfy.requests("/upload/image")) == 1


def test_an_optional_reference_with_its_own_fixture_is_sent(
    project: Path, shipped: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    make_optional(shipped, "image_2", keep_fixture=True)

    code = main(["setup", "template:qwen-image-edit"])

    assert code == ExitCode.OK, capsys.readouterr().out
    first = submitted(fake_comfy)[0]
    assert first[IMAGE_2_NODE]["class_type"] == "LoadImage"
    assert first["10"]["inputs"]["image2"] == [IMAGE_2_NODE, 0]


def test_setup_rejects_an_optional_reference_whose_removal_would_remove_an_output(
    project: Path, shipped: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # image_1 feeds the VAEEncode's required `pixels`: leaving it out would cut the
    # graph down to nothing.
    make_optional(shipped, "image_1", keep_fixture=True)

    code = main(["setup", "template:qwen-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.VALIDATION_FAILED, out
    problem = lines(out, "PRUNES_OUTPUT")[0]
    assert re.search(r"param=image_1\b", problem), problem
