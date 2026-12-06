"""`cg setup` with several Sources: check all, install in order, one summary line per Source."""

import io
import json
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy, FakeDisk

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
GATED = "gated-checkpoint.safetensors"
COMMIT = "c" * 40
FANCY = "https://github.com/fancy/ComfyUI-Fancy"
FANCY_NODES = 'NODE_CLASS_MAPPINGS = {"FancyUpscaler": object}\n'


class NoTerminal(io.StringIO):
    def isatty(self) -> bool:
        return False


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.setattr("sys.stdin", NoTerminal(""))
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    fake_comfy.add_model("checkpoints", CHECKPOINT)
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def summary(out: str) -> list[str]:
    """The end summary: the READY / FAILED / DROPPED lines, in order."""
    return [
        line for line in out.splitlines() if line.split(" ", 1)[0] in ("READY", "FAILED", "DROPPED")
    ]


def txt2img_as(tmp_path: Path, name: str, *, checkpoint: str = CHECKPOINT) -> Path:
    """The txt2img fixture saved as `<name>.json`, loading `checkpoint`."""
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["4"]["inputs"]["ckpt_name"] = checkpoint
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(graph))
    return path


def gated_in_catalog(project: Path, net: FakeInternet) -> None:
    file = net.hf_file("someone/gated", GATED, b"gated weights", gated=True)
    entry = {
        "filename": GATED,
        "dest": "checkpoints",
        "url": net.hf_url(file),
        "sha256": file.sha256,
        "size": file.size,
    }
    (project / "catalog.json").write_text(json.dumps({"models": [entry]}))


def broken_mapping(project: Path, workflow: str) -> None:
    """A Workflow folder whose mapping.json is not JSON: its setup fails after the check."""
    folder = project / "workflows" / workflow
    folder.mkdir(parents=True)
    (folder / "mapping.json").write_text("{ not json")


def test_mixed_sources_install_in_order_and_each_is_ready(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", "ace_step_1.5_turbo_aio.safetensors")
    api = (FIXTURES / "txt2img.json").read_text()
    url = fake_internet.hf_url(
        fake_internet.hf_file("someone/flows", "from_url.json", api.encode())
    )

    code = main(["setup", str(FIXTURES / "txt2img.json"), "template:ace-step-music", url])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert [line.split()[:2] for line in summary(out)] == [
        ["READY", "txt2img"],
        ["READY", "ace-step-music"],
        ["READY", "from_url"],
    ]
    assert [line.split()[1] for line in lines(out, "WROTE")] == [
        (project / "workflows" / name).as_posix()
        for name in ("txt2img", "ace-step-music", "from_url")
    ]
    assert out.splitlines()[-1].startswith("READY from_url")


def test_a_failing_source_does_not_stop_the_next_and_is_failed_in_the_summary(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken_mapping(project, "first")

    code = main(["setup", str(txt2img_as(tmp_path, "first")), str(txt2img_as(tmp_path, "second"))])

    out = capsys.readouterr().out
    assert code == ExitCode.VALIDATION_FAILED, out
    first = str(tmp_path / "first.json")
    assert summary(out) == [
        f"FAILED first reason=validation_failed exit=6 source={first}",
        f"READY second dir={(project / 'workflows' / 'second').as_posix()}",
    ]


def test_a_source_with_blockers_is_dropped_and_the_others_still_install(
    project: Path,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gated_in_catalog(project, fake_internet)
    gated = txt2img_as(tmp_path, "gated", checkpoint=GATED)

    code = main(["setup", str(gated), str(txt2img_as(tmp_path, "open"))])

    out = capsys.readouterr().out
    assert code == ExitCode.MISSING_SECRET, out
    [secret] = lines(out, "MISSING_SECRET")
    assert secret.startswith(f"MISSING_SECRET HF_TOKEN file={GATED} ")
    assert summary(out) == [
        f"DROPPED gated blockers=MISSING_SECRET source={gated}",
        f"READY open dir={(project / 'workflows' / 'open').as_posix()}",
    ]
    assert not (project / "workflows" / "gated" / "workflow.json").exists()
    assert not fake_internet.cdn_requests


def test_the_exit_code_is_the_first_failures_in_source_order(
    project: Path,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gated_in_catalog(project, fake_internet)
    broken_mapping(project, "first")
    sources = [txt2img_as(tmp_path, "first"), txt2img_as(tmp_path, "gated", checkpoint=GATED)]

    code = main(["setup", *map(str, sources)])

    out = capsys.readouterr().out
    assert code == ExitCode.VALIDATION_FAILED, out
    assert [line.split()[0] for line in summary(out)] == ["FAILED", "DROPPED"]


def test_name_with_several_sources_is_a_usage_error(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = [str(txt2img_as(tmp_path, "one")), str(txt2img_as(tmp_path, "two"))]

    with pytest.raises(SystemExit) as exit_info:
        main(["setup", *sources, "--name", "both"])

    assert exit_info.value.code == ExitCode.USAGE
    assert "--name" in capsys.readouterr().err
    assert not (project / "workflows" / "both").exists()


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


def test_a_dropped_source_shows_its_check_lines_once_and_keeps_the_pin_for_approve(
    project: Path,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["setup", str(fancy_source(tmp_path, fake_internet))])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    assert len(lines(out, "SOURCE")) == 1
    assert len(lines(out, "NODE_PACK")) == 1
    assert len(lines(out, "NEEDS_APPROVAL")) == 1
    assert summary(out)[-1].startswith("DROPPED fancy blockers=NEEDS_APPROVAL ")
    manifest = json.loads((project / "workflows" / "fancy" / "manifest.json").read_text())
    assert [pack["commit"] for pack in manifest["node_packs"]] == [COMMIT]


def test_a_ready_source_prints_each_check_line_once(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", str(txt2img_as(tmp_path, "once"))])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert len(lines(out, "SOURCE")) == 1
    assert len(lines(out, "VRAM")) == 1
    assert len(lines(out, "WROTE")) == 1


def test_a_source_whose_downloads_no_longer_fit_after_the_earlier_ones_is_dropped(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_disk: FakeDisk,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    entries: list[dict[str, object]] = []
    for filename, content in (("one.safetensors", b"one" * 100), ("two.safetensors", b"two" * 100)):
        file = fake_internet.hf_file(f"someone/{filename}", filename, content)
        entries.append(
            {
                "filename": filename,
                "dest": "checkpoints",
                "url": fake_internet.hf_url(file),
                "sha256": file.sha256,
                "size": file.size,
            }
        )
    (project / "catalog.json").write_text(json.dumps({"models": entries}))
    fake_disk.free = 500
    first = txt2img_as(tmp_path, "first", checkpoint="one.safetensors")
    second = txt2img_as(tmp_path, "second", checkpoint="two.safetensors")

    code = main(["setup", str(first), str(second), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "NO_SPACE") == ["NO_SPACE second need=300 free=200"]
    assert summary(out) == [
        f"READY first dir={(project / 'workflows' / 'first').as_posix()}",
        f"DROPPED second blockers=NO_SPACE source={second}",
    ]
    checkpoints = fake_comfy.root / "models" / "checkpoints"
    assert (checkpoints / "one.safetensors").exists()
    assert not (checkpoints / "two.safetensors").exists()
