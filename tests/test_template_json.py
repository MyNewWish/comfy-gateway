"""A Predefined Template's `template.json`: its Manifest seed (`min_vram_gb`, Node packs)
and its provenance, as `cg templates` and `cg setup template:<name>` read them."""

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi

Z_IMAGE = [
    ("diffusion_models", "z_image_turbo_int8_convrot.safetensors"),
    ("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"),
    ("vae", "ae.safetensors"),
]


@pytest.fixture
def shipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the shipped Predefined Templates, editable by the test."""
    folder = tmp_path / "shipped"
    shutil.copytree(templates.TEMPLATES_DIR, folder, ignore=shutil.ignore_patterns("*.py*"))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", folder)
    return folder


def edit_template_json(shipped: Path, name: str, **changes: Any) -> None:
    path = shipped / name / "template.json"
    data = json.loads(path.read_text("utf-8"))
    data.update(changes)
    data = {key: value for key, value in data.items() if value is not None}  # None removes
    path.write_text(json.dumps(data), "utf-8")


def fields(line: str) -> dict[str, str]:
    """The `key=value` fields of an item line, JSON-quoted values unquoted."""
    pairs = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)', line)
    return {key: json.loads(value) if value.startswith('"') else value for key, value in pairs}


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def row(out: str, name: str) -> dict[str, str]:
    return next(fields(line) for line in lines(out, "TEMPLATE") if line.split()[1] == name)


def test_a_templates_min_vram_gb_rates_it_in_the_inventory_instead_of_its_model_sizes(
    project: Path,
    shipped: Path,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # By Catalog sizes Z-Image needs 13 GB: `ok` on the fake's 24 GB GPU.
    edit_template_json(shipped, "z-image-turbo", manifest={"min_vram_gb": 30})

    assert main(["templates"]) == ExitCode.OK
    listed = row(capsys.readouterr().out, "z-image-turbo")

    assert (listed["need_gb"], listed["gpu_gb"], listed["rating"]) == ("30", "24", "tight")


def test_a_template_whose_min_vram_gb_the_gpu_cannot_hold_is_hidden_unless_all(
    project: Path,
    shipped: Path,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    edit_template_json(shipped, "z-image-turbo", manifest={"min_vram_gb": 80})

    assert main(["templates"]) == ExitCode.OK
    assert "TEMPLATE z-image-turbo " not in capsys.readouterr().out
    assert main(["templates", "--all"]) == ExitCode.OK
    assert row(capsys.readouterr().out, "z-image-turbo")["rating"] == "insufficient"


def test_setup_writes_the_templates_manifest_seed_into_the_workflows_manifest(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    edit_template_json(shipped, "z-image-turbo", manifest={"min_vram_gb": 30})
    for folder, filename in Z_IMAGE:
        fake_comfy.add_model(folder, filename)

    code = main(["setup", "template:z-image-turbo"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    vram = fields(lines(out, "VRAM")[0])
    assert (vram["need_gb"], vram["rating"]) == ("30", "tight")
    manifest = json.loads(
        (project / "workflows" / "z-image-turbo" / "manifest.json").read_text("utf-8")
    )
    assert manifest["min_vram_gb"] == 30
    # Installed, the row reads the Workflow's Manifest: the same need.
    assert main(["templates"]) == ExitCode.OK
    assert row(capsys.readouterr().out, "z-image-turbo")["need_gb"] == "30"


def test_rerunning_setup_takes_a_newer_templates_min_vram_gb(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for folder, filename in Z_IMAGE:
        fake_comfy.add_model(folder, filename)
    edit_template_json(shipped, "z-image-turbo", manifest={"min_vram_gb": 30}, version="2")
    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out
    edit_template_json(shipped, "z-image-turbo", manifest={"min_vram_gb": 12}, version="3")

    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out

    manifest = json.loads(
        (project / "workflows" / "z-image-turbo" / "manifest.json").read_text("utf-8")
    )
    assert manifest["min_vram_gb"] == 12


@pytest.mark.parametrize(
    "changes",
    [
        {"manifest": {"min_vram_gb": "lots"}},
        {"manifest": {"models": []}},
        {"manifest": {"node_packs": [{"repo": "https://github.com/a/b"}]}},
        {"manifest": {"node_packs": [{"repo": "r", "commit": "c", "classes": "MyNode"}]}},
        {"manifest": {"node_packs": [{"repo": "r", "commit": "c", "classes": ["MyNode", ""]}]}},
        {"provenance": {"iv_studio": 3}},
        {"provenance": {"github": "somewhere"}},
        {"provenance": "iv-studio"},
        {"provenance": None},
        {"provenance": {"iv_studio": "images service, zimage family"}},
    ],
    ids=[
        "min_vram_gb",
        "unknown-key",
        "pack-without-commit",
        "classes-not-a-list",
        "empty-class",
        "not-text",
        "unknown",
        "not-obj",
        "no-provenance",
        "no-comfyui-template",
    ],
)
def test_an_invalid_template_json_is_reported_by_templates_and_setup(
    changes: dict[str, Any],
    project: Path,
    shipped: Path,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    edit_template_json(shipped, "z-image-turbo", **changes)

    assert main(["templates", "--all"]) == ExitCode.ERROR
    out = capsys.readouterr().out
    assert lines(out, "INVALID_TEMPLATE")[0].startswith("INVALID_TEMPLATE z-image-turbo ")
    assert "TEMPLATE ltx-t2v " in out  # the other Templates are still listed

    assert main(["setup", "template:z-image-turbo"]) == ExitCode.ERROR
    error = lines(capsys.readouterr().out, "SOURCE_ERROR")[0]
    assert "template.json" in error


def test_provenance_names_the_iv_studio_graph_and_the_comfyui_template(
    shipped: Path,
) -> None:
    edit_template_json(
        shipped,
        "z-image-turbo",
        provenance={"iv_studio": "images service, zimage family", "comfyui_template": "x_y"},
    )

    template = templates.find("z-image-turbo")

    assert template is not None
    assert template.provenance == {
        "iv_studio": "images service, zimage family",
        "comfyui_template": "x_y",
    }


@pytest.mark.parametrize(
    ("template", "shown"),
    [
        ("h3-t2v", "MiniMax H3"),
        ("h3-flf2v", "MiniMax H3"),
        ("h3-ref2v", "MiniMax H3"),
        ("h3-image-t2i", "MiniMax-H3-Image"),
        ("h3-image-edit", "MiniMax-H3-Image"),
        ("music3", "MiniMax-Music3"),
    ],
)
def test_a_minimax_templates_description_names_the_licences_attribution_term(
    template: str, shown: str
) -> None:
    # Each MiniMax licence (section IV.2, or 3.1 for Music3): a commercial product or
    # service that uses the model must prominently display its name in its user interface.
    found = templates.find(template)

    assert found is not None
    assert f'show "{shown}" in its user interface' in found.description


@pytest.mark.parametrize("template", [t.name for t in templates.predefined()])
def test_every_shipped_template_json_is_valid(template: str) -> None:
    found = templates.find(template)

    assert found is not None
    found.check()
