"""`cg templates` as the inventory: each Predefined Template's install state, download size,
VRAM need and rating for this machine's GPU, and requirements, with ComfyUI up or down."""

import json
import re
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy, FakeNvidiaSmi

# Bundled Catalog sizes of each Template's model files, in bytes.
Z_IMAGE = {
    ("diffusion_models", "z_image_turbo_int8_convrot.safetensors"): 6201001296,
    ("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"): 5631994051,
    ("vae", "ae.safetensors"): 335304388,
}
LTX_LICENCE = "https://huggingface.co/Lightricks/LTX-2.5"


def small_gpu(gib: int) -> dict[str, object]:
    return {
        "name": "Small",
        "memory.total": gib * 1024,
        "driver_version": "1",
        "compute_cap": "8.6",
    }


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    return project_dir


def fields(line: str) -> dict[str, str]:
    """The `key=value` fields of an item line, JSON-quoted values unquoted."""
    pairs = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)', line)
    return {key: json.loads(value) if value.startswith('"') else value for key, value in pairs}


def rows(out: str) -> dict[str, dict[str, str]]:
    """The predefined section's `TEMPLATE` rows, by name."""
    return {
        line.split()[1]: fields(line)
        for line in out.splitlines()
        if line.startswith("TEMPLATE ") and " section=predefined" in line
    }


def inventory(capsys: pytest.CaptureFixture[str], *args: str) -> dict[str, dict[str, str]]:
    code = main(["templates", *args])
    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    return rows(out)


def test_a_template_with_nothing_on_disk_shows_not_installed_its_download_size_and_vram_fit(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    row = inventory(capsys)["z-image-turbo"]

    assert row["state"] == "not_installed"
    assert row["size"] == str(sum(Z_IMAGE.values()))
    assert (row["need_gb"], row["gpu_gb"], row["rating"]) == ("13", "24", "ok")
    assert row["requires"] == "none"
    assert "remaining" not in row


def test_a_template_with_some_models_on_disk_is_partial_with_the_bytes_left_to_download(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("vae", "ae.safetensors")

    row = inventory(capsys)["z-image-turbo"]

    assert row["state"] == "partial"
    assert row["remaining"] == str(6201001296 + 5631994051)
    assert row["size"] == str(sum(Z_IMAGE.values()))


def test_a_template_set_up_with_all_its_models_is_installed(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for folder, filename in Z_IMAGE:
        fake_comfy.add_model(folder, filename)
    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out

    listed = inventory(capsys)

    assert listed["z-image-turbo"]["state"] == "installed"
    assert "remaining" not in listed["z-image-turbo"]
    assert listed["flux2-klein-txt2img"]["state"] == "not_installed"


def test_a_gated_template_requires_a_hugging_face_token_and_its_licence(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = inventory(capsys, "--all")

    assert (listed["ltx-t2v"]["requires"], listed["ltx-t2v"]["licence"]) == (
        "HF_TOKEN",
        LTX_LICENCE,
    )
    assert listed["wan-i2v"]["requires"] == "none"
    assert "licence" not in listed["wan-i2v"]


def test_a_small_gpu_hides_templates_rated_insufficient_unless_all(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(16))

    shown = inventory(capsys)
    everything = inventory(capsys, "--all")

    assert set(shown) == {"ace-step-music", "z-image-turbo", "flux2-klein-txt2img", "wan-i2v"}
    assert {name: row["rating"] for name, row in everything.items()} == {
        "ace-step-music": "ok",
        "z-image-turbo": "ok",
        "flux2-klein-txt2img": "tight",
        "wan-i2v": "tight",
        "qwen-image-edit": "insufficient",
        "ltx-t2v": "insufficient",
    }
    assert everything["qwen-image-edit"]["gpu_gb"] == "16"


def test_tight_templates_are_shown_and_marked_slower_offloading(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(16))

    listed = inventory(capsys)

    assert listed["wan-i2v"]["rating"] == "tight"
    assert listed["wan-i2v"]["note"] == "slower, offloads"
    assert "note" not in listed["z-image-turbo"]


def test_with_no_gpu_detected_nothing_is_hidden_and_the_rating_is_unknown(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus()

    listed = inventory(capsys)

    assert len(listed) == 6
    assert {row["rating"] for row in listed.values()} == {"unknown"}
    assert listed["ltx-t2v"]["need_gb"] == "41.5"
    assert all("gpu_gb" not in row for row in listed.values())


def test_with_comfyui_down_the_inventory_still_reads_each_templates_state_from_disk(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for folder, filename in Z_IMAGE:
        fake_comfy.add_model(folder, filename)
    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out
    fake_comfy.add_model("vae", "flux2-vae.safetensors")
    fake_comfy.stop()

    listed = inventory(capsys, "--all")

    assert len(listed) == 6
    assert listed["z-image-turbo"]["state"] == "installed"
    assert listed["flux2-klein-txt2img"]["state"] == "partial"
    assert listed["ltx-t2v"]["state"] == "not_installed"


def test_without_a_known_models_folder_the_state_is_unknown(
    project_dir: Path,
    fake_nvidia_smi: FakeNvidiaSmi,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A Project with ComfyUI down and no COMFY_ROOT: nothing tells where the models are.
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))

    listed = inventory(capsys)

    assert {row["state"] for row in listed.values()} == {"unknown"}
    assert listed["z-image-turbo"]["size"] == str(sum(Z_IMAGE.values()))
