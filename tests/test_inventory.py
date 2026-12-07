"""`cg templates` as the inventory: each Predefined Template's install state, download size,
VRAM need and rating for this machine's GPU, and requirements, with ComfyUI up or down."""

import json
import re
import shutil
from pathlib import Path

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from curated import CURATED
from fakes.plugin import FakeComfy, FakeNvidiaSmi

# Bundled Catalog sizes of each Template's model files, in bytes.
Z_IMAGE = {
    ("diffusion_models", "z_image_turbo_int8_convrot.safetensors"): 6201001296,
    ("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"): 5631994051,
    ("vae", "ae.safetensors"): 335304388,
}
LTX_LICENCE = "https://huggingface.co/Lightricks/LTX-2.5"
TXT2IMG = Path(__file__).parent / "fixtures" / "workflows" / "txt2img.json"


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
    """The `TEMPLATE` rows, by name."""
    return {
        line.split()[1]: fields(line) for line in out.splitlines() if line.startswith("TEMPLATE ")
    }


def inventory(capsys: pytest.CaptureFixture[str], *args: str) -> dict[str, dict[str, str]]:
    """The predefined section's rows."""
    code = main(["templates", *args])
    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    return {name: row for name, row in rows(out).items() if row["section"] == "predefined"}


def test_a_template_with_nothing_on_disk_shows_not_installed_its_download_size_and_vram_fit(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    row = inventory(capsys)["z-image-turbo"]

    assert row["state"] == "not_installed"
    assert row["size"] == str(sum(Z_IMAGE.values()))
    assert (row["need_gb"], row["gpu_gb"], row["rating"]) == ("6.6", "24", "ok")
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


def test_each_template_is_rated_by_its_largest_model_on_a_16gb_gpu(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(16))

    shown = inventory(capsys)
    everything = inventory(capsys, "--all")

    expected = {name: curated.rating_16gb for name, curated in CURATED.items()}
    assert {name: row["rating"] for name, row in everything.items()} == expected
    assert set(shown) == {name for name, rating in expected.items() if rating != "insufficient"}
    assert everything["qwen-image-edit"]["gpu_gb"] == "16"


def test_models_loaded_one_at_a_time_need_only_the_largest_one_in_vram(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(16))

    ltx = inventory(capsys)["ltx-t2v"]

    assert int(ltx["size"]) / 1024**3 > 35
    assert float(ltx["need_gb"]) < 24
    assert ltx["rating"] == "tight"


def test_a_small_gpu_hides_templates_rated_insufficient_unless_all(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(8))

    shown = inventory(capsys)
    everything = inventory(capsys, "--all")

    assert everything["ltx-t2v"]["rating"] == "insufficient"
    assert "ltx-t2v" not in shown
    assert shown["z-image-turbo"]["rating"] == "ok"


def test_tight_templates_are_shown_and_marked_slower_offloading(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(small_gpu(16))

    listed = inventory(capsys)

    assert listed["ltx-t2v"]["rating"] == "tight"
    assert listed["ltx-t2v"]["note"] == "slower, offloads"
    assert "note" not in listed["z-image-turbo"]


def test_with_no_gpu_detected_nothing_is_hidden_and_the_rating_is_unknown(
    project: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus()

    listed = inventory(capsys)

    assert set(listed) == set(CURATED)
    assert {row["rating"] for row in listed.values()} == {"unknown"}
    assert listed["ltx-t2v"]["need_gb"] == "23"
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

    assert set(listed) == set(CURATED)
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


@pytest.fixture
def shipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the shipped Predefined Templates, as a newer `cg` would ship them."""
    folder = tmp_path / "shipped"
    shutil.copytree(templates.TEMPLATES_DIR, folder, ignore=shutil.ignore_patterns("*.py*"))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", folder)
    return folder


def ship_version(shipped: Path, name: str, version: str) -> None:
    path = shipped / name / "template.json"
    data = json.loads(path.read_text("utf-8"))
    data["version"] = version
    path.write_text(json.dumps(data), "utf-8")


def set_up_z_image(fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]) -> None:
    for folder, filename in Z_IMAGE:
        fake_comfy.add_model(folder, filename)
    assert main(["setup", "template:z-image-turbo"]) == ExitCode.OK, capsys.readouterr().out
    capsys.readouterr()


def test_an_installed_template_shows_update_available_when_a_newer_version_ships(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ship_version(shipped, "z-image-turbo", "1")
    set_up_z_image(fake_comfy, capsys)
    ship_version(shipped, "z-image-turbo", "2")

    row = inventory(capsys)["z-image-turbo"]

    assert row["update_available"] == "yes"
    assert (row["installed_version"], row["version"]) == ("1", "2")


def test_an_installed_template_at_the_shipped_version_is_not_flagged(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ship_version(shipped, "z-image-turbo", "3")
    set_up_z_image(fake_comfy, capsys)

    listed = inventory(capsys)

    assert listed["z-image-turbo"]["installed_version"] == "3"
    assert all("update_available" not in row for row in listed.values())


def test_rerunning_setup_after_an_update_clears_the_flag_and_keeps_mapping_edits(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ship_version(shipped, "z-image-turbo", "9")
    set_up_z_image(fake_comfy, capsys)
    path = project / "workflows" / "z-image-turbo" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    mapping["prompt_guide"] = "Only head-and-shoulders portraits."
    path.write_text(json.dumps(mapping), "utf-8")
    ship_version(shipped, "z-image-turbo", "10")
    assert inventory(capsys)["z-image-turbo"]["update_available"] == "yes"

    code = main(["setup", "template:z-image-turbo"])

    assert code == ExitCode.OK, capsys.readouterr().out
    row = inventory(capsys)["z-image-turbo"]
    assert "update_available" not in row
    assert row["installed_version"] == "10"
    kept = json.loads(path.read_text("utf-8"))
    assert kept["prompt_guide"] == "Only head-and-shoulders portraits."


def test_a_custom_workflow_row_shows_its_state_size_vram_fit_and_requirements(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", "v1-5-pruned-emaonly.safetensors")  # b"weights"
    assert main(["setup", str(TXT2IMG)]) == ExitCode.OK, capsys.readouterr().out
    path = project / "workflows" / "txt2img" / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["min_vram_gb"] = 30
    path.write_text(json.dumps(manifest), "utf-8")
    fake_comfy.stop()  # read from disk alone

    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    row = rows(out)["txt2img"]
    assert row["section"] == "custom"
    assert row["state"] == "installed"
    assert row["size"] == str(len(b"weights"))
    assert (row["need_gb"], row["gpu_gb"], row["rating"]) == ("30", "24", "tight")
    assert row["note"] == "slower, offloads"
    assert row["requires"] == "none"


def test_a_custom_workflow_its_gpu_cannot_hold_is_hidden_unless_all(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", "v1-5-pruned-emaonly.safetensors")
    assert main(["setup", str(TXT2IMG)]) == ExitCode.OK, capsys.readouterr().out
    path = project / "workflows" / "txt2img" / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["min_vram_gb"] = 80
    path.write_text(json.dumps(manifest), "utf-8")

    assert main(["templates"]) == ExitCode.OK
    assert "txt2img" not in rows(capsys.readouterr().out)
    assert main(["templates", "--all"]) == ExitCode.OK
    assert rows(capsys.readouterr().out)["txt2img"]["rating"] == "insufficient"


def test_custom_workflows_never_show_update_available(
    project: Path,
    shipped: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", "v1-5-pruned-emaonly.safetensors")
    fake_comfy.add_template("official-txt2img", json.loads(TXT2IMG.read_text("utf-8")))
    assert main(["setup", str(TXT2IMG)]) == ExitCode.OK, capsys.readouterr().out
    assert main(["setup", "template:official-txt2img"]) == ExitCode.OK, capsys.readouterr().out
    capsys.readouterr()
    for name in ("z-image-turbo", "ace-step-music"):
        ship_version(shipped, name, "99")

    code = main(["templates", "--all"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    listed = rows(out)
    assert listed["txt2img"]["section"] == "custom"
    assert listed["official-txt2img"]["section"] == "custom"
    assert "update_available" not in out
    manifest = json.loads(
        (project / "workflows" / "official-txt2img" / "manifest.json").read_text("utf-8")
    )
    assert "version" not in manifest["source"]
