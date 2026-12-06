"""`cg setup --check`: every blocker of a Source, with nothing downloaded, installed or written."""

import io
import json
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy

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
