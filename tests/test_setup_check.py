"""`cg setup --check`: every blocker of a Source, with nothing downloaded, installed or written."""

import io
import json
from pathlib import Path

import pytest

from comfy_gateway import models
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from curated import CURATED
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy, FakeDisk
from template_helpers import fields

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
COMMIT = "c" * 40
FANCY = "https://github.com/fancy/ComfyUI-Fancy"
FANCY_NODES = 'NODE_CLASS_MAPPINGS = {"FancyUpscaler": object}\n'
WEIGHTS = bytes(range(256)) * 64


class NoTerminal(io.StringIO):
    def isatty(self) -> bool:
        return False


@pytest.fixture
def project(
    project_dir: Path,
    fake_comfy: FakeComfy,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.setattr("sys.stdin", NoTerminal(""))
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def checkpoint_in_catalog(project: Path, net: FakeInternet, *, gated: bool = False) -> None:
    file = net.hf_file("Comfy-Org/sd15", CHECKPOINT, WEIGHTS, gated=gated)
    entry = {
        "filename": CHECKPOINT,
        "dest": "checkpoints",
        "url": net.hf_url(file),
        "sha256": file.sha256,
        "size": file.size,
    }
    (project / "catalog.json").write_text(json.dumps({"models": [entry]}))


def fancy_source(tmp_path: Path, net: FakeInternet) -> Path:
    """txt2img with a node class only the (unapproved) Fancy Node pack provides."""
    net.github_repo("fancy", "ComfyUI-Fancy", COMMIT, {"__init__.py": FANCY_NODES})
    net.manager_nodes(FANCY, ["FancyUpscaler"])
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["20"] = {"class_type": "FancyUpscaler", "inputs": {"image": ["8", 0]}}
    graph["9"]["inputs"]["images"] = ["20", 0]
    source = tmp_path / "fancy.json"
    source.write_text(json.dumps(graph))
    return source


def test_check_reports_a_pack_approval_and_a_missing_secret_together_and_writes_nothing(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_in_catalog(project, fake_internet, gated=True)

    code = main(["setup", str(fancy_source(tmp_path, fake_internet)), "--check", "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    assert lines(out, "NEEDS_APPROVAL") == [
        f"NEEDS_APPROVAL fancy/ComfyUI-Fancy commit={COMMIT} verdict=low "
        f'fix="cg approve fancy/ComfyUI-Fancy@{COMMIT}"'
    ]
    [secret] = lines(out, "MISSING_SECRET")
    assert secret.startswith(f"MISSING_SECRET HF_TOKEN file={CHECKPOINT} ")
    assert not (project / "workflows" / "fancy").exists()
    assert not (fake_comfy.root / "custom_nodes").exists()
    assert not fake_internet.cdn_requests
    assert not lines(out, "READY")


def test_check_lists_downloads_awaiting_confirmation_without_downloading(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_in_catalog(project, fake_internet)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--check"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_CONFIRMATION, out
    assert lines(out, "CONFIRM")
    assert not fake_internet.cdn_requests
    assert not (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).exists()
    assert not (project / "workflows" / "txt2img").exists()


def test_check_exits_0_when_nothing_blocks_and_still_writes_no_workflow_folder(
    project: Path,
    fake_comfy: FakeComfy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", CHECKPOINT)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--check"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not (project / "workflows" / "txt2img").exists()
    assert not lines(out, "READY")
    assert not [r for r in fake_comfy.requests("/prompt") if r.get("method") == "POST"]


GATED = "gated-checkpoint.safetensors"


def txt2img_as(tmp_path: Path, name: str, *, checkpoint: str = CHECKPOINT) -> Path:
    """The txt2img fixture saved as `<name>.json`, loading `checkpoint`."""
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["4"]["inputs"]["ckpt_name"] = checkpoint
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(graph))
    return path


def in_catalog(project: Path, net: FakeInternet, *files: tuple[str, bytes, bool]) -> list[int]:
    """Catalog entries for (filename, content, gated) checkpoints; returns their sizes."""
    entries: list[dict[str, object]] = []
    for filename, content, gated in files:
        file = net.hf_file(f"someone/{filename}", filename, content, gated=gated)
        entries.append(
            {
                "filename": filename,
                "dest": "checkpoints",
                "url": net.hf_url(file),
                "sha256": file.sha256,
                "size": file.size,
            }
        )
    (project / "catalog.json").write_text(json.dumps({"models": entries}))
    return [int(str(e["size"])) for e in entries]


def test_check_over_several_sources_lists_every_blocker_and_writes_nothing(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", CHECKPOINT)
    in_catalog(project, fake_internet, (GATED, b"gated weights", True))
    gated = txt2img_as(tmp_path, "gated", checkpoint=GATED)
    fancy = fancy_source(tmp_path, fake_internet)
    ready = txt2img_as(tmp_path, "ready")

    code = main(["setup", str(gated), str(fancy), str(ready), "--check"])

    out = capsys.readouterr().out
    assert code == ExitCode.MISSING_SECRET, out
    [secret] = lines(out, "MISSING_SECRET")
    assert secret.startswith(f"MISSING_SECRET HF_TOKEN file={GATED} url=")
    assert "/someone/" in secret.split("url=", 1)[1].split()[0]
    assert "HF_TOKEN=<token> in .env" in secret
    assert lines(out, "NEEDS_APPROVAL") == [
        f"NEEDS_APPROVAL fancy/ComfyUI-Fancy commit={COMMIT} verdict=low "
        f'fix="cg approve fancy/ComfyUI-Fancy@{COMMIT}"'
    ]
    assert lines(out, "PACK")[0].startswith("PACK fancy/ComfyUI-Fancy ")
    assert lines(out, "BLOCKED") == [
        f"BLOCKED gated blockers=MISSING_SECRET source={gated}",
        f"BLOCKED fancy blockers=NEEDS_APPROVAL source={fancy}",
    ]
    assert lines(out, "CLEAR") == [f"CLEAR ready source={ready}"]
    assert list((project / "workflows").iterdir()) == []
    assert not (fake_comfy.root / "custom_nodes").exists()
    assert not fake_internet.cdn_requests
    assert not [r for r in fake_comfy.requests("/prompt") if r.get("method") == "POST"]


def test_check_lists_a_disk_space_blocker_when_all_downloads_do_not_fit_together(
    project: Path,
    fake_internet: FakeInternet,
    fake_disk: FakeDisk,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    one, two = in_catalog(
        project,
        fake_internet,
        ("one.safetensors", WEIGHTS, False),
        ("two.safetensors", WEIGHTS + b"more", False),
    )
    fake_disk.free = one + two - 1
    first = txt2img_as(tmp_path, "first", checkpoint="one.safetensors")
    second = txt2img_as(tmp_path, "second", checkpoint="two.safetensors")

    code = main(["setup", str(first), str(second), "--check", "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "DISK") == [f"DISK total sources=2 need={one + two} free={one + two - 1}"]
    assert lines(out, "NO_SPACE") == [f"NO_SPACE second need={two} free={two - 1}"]
    assert lines(out, "CLEAR") == [f"CLEAR first source={first}"]
    assert lines(out, "BLOCKED") == [f"BLOCKED second blockers=NO_SPACE source={second}"]
    assert not fake_internet.cdn_requests


def test_check_counts_a_model_two_sources_share_once(
    project: Path,
    fake_internet: FakeInternet,
    fake_disk: FakeDisk,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    [size] = in_catalog(project, fake_internet, ("shared.safetensors", WEIGHTS, False))
    fake_disk.free = size
    first = txt2img_as(tmp_path, "first", checkpoint="shared.safetensors")
    second = txt2img_as(tmp_path, "second", checkpoint="shared.safetensors")

    code = main(["setup", str(first), str(second), "--check", "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "DISK") == [f"DISK total sources=2 need={size} free={size}"]
    assert not lines(out, "NO_SPACE")
    assert len(lines(out, "CLEAR")) == 2


def gated_models() -> dict[str, dict[str, str]]:
    """The bundled Catalog's gated entries, by filename."""
    entries = json.loads((Path(models.__file__).parent / "catalog.json").read_text("utf-8"))
    return {e["filename"]: e for e in entries["models"] if e.get("gated")}


GATED_TEMPLATES = sorted(
    name
    for name, curated in CURATED.items()
    if any(filename in gated_models() for _, filename in curated.models)
)


def test_the_gated_templates_include_flux2_klein_9b_and_flux3_klein() -> None:
    assert {
        "flux2-klein-9b-t2i",
        "flux2-klein-9b-edit",
        "flux3-klein-t2i",
        "flux3-klein-edit",
    } <= set(GATED_TEMPLATES)


@pytest.mark.parametrize("template", GATED_TEMPLATES)
def test_check_of_a_gated_template_without_a_token_names_hf_token_and_the_licence_page(
    template: str,
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    gated = gated_models()
    for folder, filename in CURATED[template].models:
        entry = gated.get(filename)
        if entry is None:
            fake_comfy.add_model(folder, filename)
            continue
        # The fake Hugging Face serves the Catalog's pinned file, behind its licence.
        repo, path = entry["url"].removeprefix("https://huggingface.co/").split("/resolve/")
        fake_internet.hf_file(repo, path.split("/", 1)[1], WEIGHTS, gated=True)

    code = main(["setup", f"template:{template}", "--check"])

    out = capsys.readouterr().out
    assert code == ExitCode.MISSING_SECRET, out
    secrets = lines(out, "MISSING_SECRET")
    assert secrets
    for secret in secrets:
        found = fields(secret)
        assert secret.startswith("MISSING_SECRET HF_TOKEN ")
        assert found["url"] == gated[found["file"]]["gated"]
        assert "accept the licence there" in found["fix"]
    assert not (project / "workflows" / template).exists()
