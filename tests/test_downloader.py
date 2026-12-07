"""The downloader choice: the built-in Fetcher, or Hugging Face's own (`huggingface_hub`).

`huggingface_hub` is replaced by a fake behind `hub.fetch_file`, the one function
that calls it; the fake writes what Hugging Face would serve into the staging folder.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.models import hub
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet, HfFile
from fakes.plugin import FakeComfy

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
WEIGHTS = bytes(range(256)) * 64


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.delenv("CG_DOWNLOADER", raising=False)
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    return project_dir


@dataclass
class FakeHub:
    """`huggingface_hub` as seen through `hub.fetch_file`."""

    net: FakeInternet
    served: bytes | None = None
    """Bytes to serve instead of the file's own (a tampered download)."""
    calls: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def fetch_file(
        self, file: hub.HubFile, *, endpoint: str, local_dir: Path, token: str | None
    ) -> Path:
        self.calls.append(
            {
                "repo": file.repo,
                "revision": file.revision,
                "path": file.path,
                "endpoint": endpoint,
                "token": token,
            }
        )
        content = self.served or self.net.hf_files[(file.repo, file.path)].content
        target = local_dir / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target


@pytest.fixture
def fake_hub(fake_internet: FakeInternet, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    fake = FakeHub(fake_internet)
    monkeypatch.setattr(hub, "fetch_file", fake.fetch_file)
    monkeypatch.setattr(hub, "available", lambda: True)
    return fake


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def catalog_checkpoint(project: Path, net: FakeInternet, **options: object) -> HfFile:
    file = net.hf_file("Comfy-Org/sd15", f"split/{CHECKPOINT}", WEIGHTS, **options)
    entry = {
        "filename": CHECKPOINT,
        "dest": "checkpoints",
        "url": net.hf_url(file),
        "sha256": file.sha256,
        "size": file.size,
    }
    (project / "catalog.json").write_text(json.dumps({"models": [entry]}))
    return file


def setup(*extra: str) -> int:
    return main(["setup", str(FIXTURES / "txt2img.json"), "--yes", "--test", "skip", *extra])


def test_the_hf_downloader_fetches_a_hugging_face_file_by_repo_revision_and_path(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_hub: FakeHub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    with (project / ".env").open("a") as env:
        env.write(f"HF_TOKEN={fake_internet.hf_token}\n")

    code = setup("--downloader", "hf")

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert fake_hub.calls == [
        {
            "repo": "Comfy-Org/sd15",
            "revision": "main",
            "path": f"split/{CHECKPOINT}",
            "endpoint": f"{fake_internet.url}/hf",
            "token": fake_internet.hf_token,
        }
    ]
    assert (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).read_bytes() == WEIGHTS
    assert lines(out, "DOWNLOADED")
    assert not fake_internet.cdn_requests


def test_a_file_from_the_hf_downloader_with_the_wrong_hash_never_lands(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_hub: FakeHub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    fake_hub.served = b"tampered"

    code = setup("--downloader", "hf")

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "HASH_MISMATCH")
    assert not (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).exists()
    staged = project / "data" / "downloads" / "hf"
    assert not [p for p in staged.rglob("*") if p.is_file()]


def test_cg_downloader_chooses_hf_and_the_flag_beats_it(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_hub: FakeHub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    monkeypatch.setenv("CG_DOWNLOADER", "hf")

    code = setup("--downloader", "builtin")

    assert code == ExitCode.OK, capsys.readouterr().out
    assert not fake_hub.calls
    assert fake_internet.cdn_requests


def test_the_downloader_setting_in_env_file_chooses_hf(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_hub: FakeHub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    with (project / ".env").open("a") as env:
        env.write("CG_DOWNLOADER=hf\n")

    code = setup()

    assert code == ExitCode.OK, capsys.readouterr().out
    assert len(fake_hub.calls) == 1
    assert not fake_internet.cdn_requests


def test_choosing_hf_without_the_extra_installed_reports_missing_dependency_first(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    monkeypatch.setattr(hub, "available", lambda: False)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--check", "--downloader", "hf"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "MISSING_DEPENDENCY") == [
        f'MISSING_DEPENDENCY huggingface_hub install="{hub.INSTALL}"'
    ]
    assert out.splitlines()[0].startswith("MISSING_DEPENDENCY ")
    assert not fake_internet.cdn_requests
