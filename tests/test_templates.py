"""The six Predefined Templates: listed by `cg templates`, set up by `cg setup template:<name>`."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi

MODELS = {
    "flux2-klein-txt2img": [
        ("diffusion_models", "flux-2-klein-4b.safetensors"),
        ("text_encoders", "qwen_3_4b.safetensors"),
        ("vae", "flux2-vae.safetensors"),
    ],
    "qwen-image-edit": [
        ("diffusion_models", "qwen_image_edit_2509_fp8_e4m3fn.safetensors"),
        ("loras", "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
        ("text_encoders", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
        ("vae", "qwen_image_vae.safetensors"),
    ],
    "wan-i2v": [
        ("diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors"),
        ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
        ("vae", "wan2.2_vae.safetensors"),
    ],
    "ltx-t2v": [
        ("diffusion_models", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
        ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
        ("vae", "ltx-2.5-video-vae-bf16.safetensors"),
        ("vae", "ltx-2.5-audio-vae-bf16.safetensors"),
    ],
    "ace-step-music": [("checkpoints", "ace_step_1.5_turbo_aio.safetensors")],
    "z-image-turbo": [
        ("diffusion_models", "z_image_turbo_int8_convrot.safetensors"),
        ("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"),
        ("vae", "ae.safetensors"),
    ],
}

PREDEFINED = {
    "flux2-klein-txt2img": "image",
    "qwen-image-edit": "image_edit",
    "wan-i2v": "video",
    "ltx-t2v": "video",
    "ace-step-music": "audio",
    "z-image-turbo": "image",
}


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


@pytest.fixture
def no_gpu(fake_nvidia_smi: FakeNvidiaSmi) -> None:
    """No GPU detected: the inventory hides nothing for VRAM."""
    fake_nvidia_smi.set_gpus()


def predefined(out: str) -> list[str]:
    """The `TEMPLATE` lines of the predefined section."""
    return [line for line in lines(out, "TEMPLATE") if " section=predefined" in line]


def test_cg_templates_lists_the_six_predefined_templates_with_their_kind(
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    listed = {line.split()[1]: line for line in predefined(out)}
    assert set(listed) == set(PREDEFINED)
    for name, kind in PREDEFINED.items():
        assert f"kind={kind}" in listed[name]
        assert f"source=template:{name}" in listed[name]


TASKS_AND_LABELS = {
    "z-image-turbo": ("text2image", "balanced"),
    "flux2-klein-txt2img": ("text2image", "fast"),
    "qwen-image-edit": ("image2image", "balanced"),
    "ltx-t2v": ("text2video", "balanced"),
    "wan-i2v": ("image2video", "balanced"),
    "ace-step-music": ("text2audio", "balanced"),
}


def fields(line: str) -> dict[str, str]:
    """The `key=value` fields of an item line, JSON-quoted values unquoted."""
    pairs = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)', line)
    return {key: json.loads(value) if value.startswith('"') else value for key, value in pairs}


def test_cg_templates_lists_each_predefined_template_with_its_task_label_and_pick_if(
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    listed = {line.split()[1]: fields(line) for line in predefined(out)}
    assert set(listed) == set(TASKS_AND_LABELS)
    for name, (task, label) in TASKS_AND_LABELS.items():
        row = listed[name]
        assert row["section"] == "predefined"
        assert row["tasks"] == task
        assert row["label"] == label
        assert row["pick_if"].strip()
        assert row["version"].strip()


def test_cg_templates_task_lists_only_the_templates_serving_that_task(
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates", "--task", "text2image"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert {line.split()[1] for line in predefined(out)} == {
        "z-image-turbo",
        "flux2-klein-txt2img",
    }


def test_cg_templates_task_with_no_predefined_template_lists_none(
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates", "--task", "reference2audio"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert predefined(out) == []


def test_cg_templates_unknown_task_is_an_error(
    no_gpu: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["templates", "--task", "text2banana"])

    assert exit_info.value.code == ExitCode.USAGE
    assert lines(capsys.readouterr().out, "TEMPLATE") == []


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def install_models(fake_comfy: FakeComfy, template: str) -> None:
    for folder, filename in MODELS[template]:
        fake_comfy.add_model(folder, filename)


def mapping_of(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "mapping.json").read_text("utf-8"))


def submitted(fake_comfy: FakeComfy) -> list[dict[str, Any]]:
    return [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if r["method"] == "POST"]


@pytest.mark.parametrize("template", sorted(PREDEFINED))
def test_each_template_sets_up_and_passes_its_test_run(
    template: str, project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, template)

    code = main(["setup", f"template:{template}"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "origin=template" in lines(out, "SOURCE")[0]
    assert lines(out, "PASS"), out
    assert out.splitlines()[-1].startswith(f"READY {template}")
    mapping = mapping_of(project, template)
    assert mapping["id"] == template
    assert mapping["kind"] == PREDEFINED[template]
    assert mapping["prompt_guide"]
    assert "prompt" in mapping["params"]
    assert mapping["test"]["overrides"]
    # The Test run drove the workflow with the Template's test prompt.
    prompts = submitted(fake_comfy)
    assert len(prompts) >= 2
    texts = json.dumps(prompts[0])
    assert json.dumps(mapping["test"]["overrides"]["prompt"])[1:-1] in texts


@pytest.mark.parametrize("template", sorted(PREDEFINED))
def test_each_templates_models_come_from_the_catalog_with_pinned_url_size_and_sha256(
    template: str, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Nothing installed, and no Hugging Face reachable: the Catalog alone must place every model.
    code = main(["setup", f"template:{template}"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_CONFIRMATION, out
    assert not lines(out, "UNRESOLVED") and not lines(out, "CANDIDATE"), out
    missing = {line.split()[1]: line for line in lines(out, "MISSING_MODEL")}
    assert set(missing) == {filename for _, filename in MODELS[template]}
    for folder, filename in MODELS[template]:
        line = missing[filename]
        assert f"dest={folder}" in line
        assert "/resolve/" in line and "size=" in line
        assert re.search(r"sha256=[0-9a-f]{64}", line), line


def test_qwen_image_edit_prompt_guide_explains_image_1_and_image_2(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "qwen-image-edit")

    assert main(["setup", "template:qwen-image-edit"]) == ExitCode.OK, capsys.readouterr().out

    mapping = mapping_of(project, "qwen-image-edit")
    guide = mapping["prompt_guide"]
    assert {"image_1", "image_2"} <= set(mapping["params"])
    assert "image_1" in guide and "image_2" in guide
    assert '"image 1"' in guide and '"image 2"' in guide
    assert "image 2" in mapping["test"]["overrides"]["prompt"]


def test_qwen_image_edit_test_run_uses_two_different_reference_fixtures(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "qwen-image-edit")

    code = main(["setup", "template:qwen-image-edit"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    # The Template's own fixtures land in the Project, per Workflow, where the user can swap them.
    fixtures = project / "fixtures" / "qwen-image-edit"
    assert sorted(p.stem for p in fixtures.iterdir()) == ["image_1", "image_2"]
    assert lines(out, "FIXTURE")
    assert len(fake_comfy.requests("/upload/image")) == 2
    first = submitted(fake_comfy)[0]
    assert first["7"]["inputs"]["image"] != first["8"]["inputs"]["image"]


def test_a_template_set_up_under_another_name_keeps_the_users_mapping_edits_on_rerun(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "z-image-turbo")
    assert main(["setup", "template:z-image-turbo", "--name", "portraits"]) == ExitCode.OK
    path = project / "workflows" / "portraits" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    assert mapping["id"] == "portraits"
    mapping["prompt_guide"] = "Only head-and-shoulders portraits."
    mapping["params"]["steps"]["default"] = 6
    mapping["params"]["steps"]["edited"] = True
    path.write_text(json.dumps(mapping), "utf-8")

    code = main(["setup", "template:z-image-turbo", "--name", "portraits"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    kept = mapping_of(project, "portraits")
    assert kept["prompt_guide"] == "Only head-and-shoulders portraits."
    assert kept["params"]["steps"]["default"] == 6
    assert kept["params"]["prompt"]["required"] is True
