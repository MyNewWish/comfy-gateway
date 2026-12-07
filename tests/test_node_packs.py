"""Node packs in `cg setup`: classes -> packs (Manager DB) -> Approval -> install -> restart."""

import io
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy, FakePython

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
COMMIT = "c" * 40
NEW_COMMIT = "d" * 40
FANCY = "https://github.com/fancy/ComfyUI-Fancy"
FANCY_NODES = """\
class FancyUpscaler:
    CATEGORY = "image"


NODE_CLASS_MAPPINGS = {
    "FancyUpscaler": FancyUpscaler,
    "FancyDenoiser": FancyUpscaler,
}
"""
FANCY_REQUIREMENTS = """\
numpy>=1.24
torch>=2.1
torchvision
TorchAudio==2.5.0
xformers; sys_platform == "linux"
triton
opencv-python  # images
"""


class Typed(io.StringIO):
    def __init__(self, text: str, *, tty: bool) -> None:
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


@pytest.fixture
def project(
    project_dir: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_comfy_python: FakePython,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    fake_comfy.add_model("checkpoints", "v1-5-pruned-emaonly.safetensors")
    return project_dir


@pytest.fixture
def fancy_pack(fake_internet: FakeInternet) -> None:
    fake_internet.github_repo(
        "fancy",
        "ComfyUI-Fancy",
        COMMIT,
        {"__init__.py": FANCY_NODES, "requirements.txt": FANCY_REQUIREMENTS},
    )
    fake_internet.pypi_package("numpy", "opencv-python", "torch", "torchvision", "torchaudio")
    fake_internet.pypi_package("xformers", "triton")
    # Another pack also offers one of the classes; the one that has both is the right one.
    fake_internet.manager_nodes(
        "https://github.com/big/ComfyUI-Big", ["FancyUpscaler", "BigNode", "BiggerNode"]
    )
    fake_internet.manager_nodes(FANCY, ["FancyUpscaler", "FancyDenoiser"])
    fake_internet.manager_nodes("https://github.com/other/ComfyUI-Other", ["Unrelated"])


def fancy_source(tmp_path: Path, name: str = "fancy") -> Path:
    """txt2img with FancyUpscaler and FancyDenoiser between the decoder and SaveImage."""
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["20"] = {"class_type": "FancyUpscaler", "inputs": {"image": ["8", 0]}}
    graph["21"] = {"class_type": "FancyDenoiser", "inputs": {"image": ["20", 0]}}
    graph["9"]["inputs"]["images"] = ["21", 0]
    source = tmp_path / f"{name}.json"
    source.write_text(json.dumps(graph))
    return source


def reboots(fake: FakeComfy) -> list[str]:
    return [r["path"] for r in fake.requests() if r["path"].endswith("/manager/reboot")]


def manifest_of(project: Path, workflow: str = "fancy") -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "manifest.json").read_text())


def test_missing_classes_resolve_to_the_pack_that_provides_them_and_wait_for_approval(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["setup", str(fancy_source(tmp_path))])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    assert lines(out, "NODE_PACK") == [
        f"NODE_PACK fancy/ComfyUI-Fancy classes=FancyDenoiser,FancyUpscaler repo={FANCY}"
    ]
    assert lines(out, "VERDICT")
    assert lines(out, "NEEDS_APPROVAL") == [
        f"NEEDS_APPROVAL fancy/ComfyUI-Fancy commit={COMMIT} verdict=low "
        f'fix="cg approve fancy/ComfyUI-Fancy@{COMMIT}"'
    ]
    [entry] = manifest_of(project)["node_packs"]
    assert entry["repo"] == FANCY
    assert entry["commit"] == COMMIT
    assert entry["classes"] == ["FancyDenoiser", "FancyUpscaler"]
    assert "approval" not in entry
    assert not (fake_comfy.root / "custom_nodes").exists()


def test_an_approved_pack_is_installed_comfyui_restarted_and_the_test_run_passes(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    before = fake_comfy.pid

    code = main(["setup", str(fancy_source(tmp_path)), "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    pack = fake_comfy.root / "custom_nodes" / "ComfyUI-Fancy"
    assert (pack / "__init__.py").read_text() == FANCY_NODES
    assert lines(out, "INSTALLED") == [
        f"INSTALLED fancy/ComfyUI-Fancy commit={COMMIT} path={pack.as_posix()}"
    ]
    assert "method=manager" in lines(out, "RESTARTED")[0]
    assert fake_comfy.pid != before
    assert lines(out, "PASS")
    assert out.splitlines()[-1].startswith("READY fancy")
    [entry] = manifest_of(project)["node_packs"]
    assert entry["approval"]["commit"] == COMMIT
    assert entry["zip"] == f"{fake_internet.url}/github/fancy/ComfyUI-Fancy/archive/{COMMIT}.zip"
    assert entry["folder"] == "ComfyUI-Fancy"


def test_without_restart_consent_comfyui_is_never_restarted_and_one_restart_needed_is_printed(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    before = fake_comfy.pid
    source = fancy_source(tmp_path)

    code = main(["setup", str(source), str(fancy_source(tmp_path, "fancier"))])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "INSTALLED")
    assert fake_comfy.pid == before
    assert not reboots(fake_comfy)
    assert not lines(out, "RESTARTED")
    fix = f"cg setup {source} {tmp_path / 'fancier.json'} --restart"
    assert lines(out, "RESTART_NEEDED") == [
        f"RESTART_NEEDED {fake_comfy.url} workflows=fancy,fancier method=cg fix={json.dumps(fix)}"
    ]
    assert not lines(out, "PASS")  # no Test run before the restart
    assert lines(out, "RESTART_PENDING") == [
        f"RESTART_PENDING fancy source={source}",
        f"RESTART_PENDING fancier source={tmp_path / 'fancier.json'}",
    ]
    for workflow in ("fancy", "fancier"):
        tested = project / "workflows" / workflow / "tested.json"
        assert json.loads(tested.read_text()) == {"level": None}  # untested until then


def test_with_restart_consent_several_picks_needing_packs_share_one_restart(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    before = fake_comfy.pid

    code = main(
        ["setup", str(fancy_source(tmp_path)), str(fancy_source(tmp_path, "fancier")), "--restart"]
    )

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert len(reboots(fake_comfy)) == 1
    assert len(lines(out, "RESTARTED")) == 1
    assert fake_comfy.pid != before
    assert not lines(out, "RESTART_NEEDED")
    assert [line.split(" dir=")[0] for line in lines(out, "READY")] == [
        "READY fancy",
        "READY fancier",
    ]


def test_a_comfyui_cg_cannot_restart_gets_method_manual_and_keeps_running(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Started outside cg: no ComfyUI-Manager to reboot it and no COMFY_LAUNCHER.
    env = project / ".env"
    kept = [line for line in env.read_text().splitlines() if not line.startswith("COMFY_LAUNCHER")]
    env.write_text("\n".join(kept) + "\n")
    monkeypatch.delenv("COMFY_LAUNCHER", raising=False)
    fake_comfy.configure(manager=False)
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    before = fake_comfy.pid
    source = fancy_source(tmp_path)

    code = main(["setup", str(source), "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert fake_comfy.is_up()
    assert fake_comfy.pid == before
    [needed] = lines(out, "RESTART_NEEDED")
    assert needed.startswith(f"RESTART_NEEDED {fake_comfy.url} workflows=fancy method=manual ")
    assert needed.endswith(f"fix={json.dumps(f'restart ComfyUI yourself, then cg setup {source}')}")
    assert lines(out, "RESTART_PENDING") == [f"RESTART_PENDING fancy source={source}"]


def test_method_manual_is_reported_without_restart_when_cg_cannot_restart_comfyui(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No ComfyUI-Manager and no COMFY_LAUNCHER: `--restart` would not help.
    env = project / ".env"
    kept = [line for line in env.read_text().splitlines() if not line.startswith("COMFY_LAUNCHER")]
    env.write_text("\n".join(kept) + "\n")
    monkeypatch.delenv("COMFY_LAUNCHER", raising=False)
    fake_comfy.configure(manager=False)
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    source = fancy_source(tmp_path)

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not reboots(fake_comfy)
    fix = f"restart ComfyUI yourself, then cg setup {source}"
    assert lines(out, "RESTART_NEEDED") == [
        f"RESTART_NEEDED {fake_comfy.url} workflows=fancy method=manual fix={json.dumps(fix)}"
    ]


def test_torch_family_requirements_are_never_installed(
    project: Path,
    fancy_pack: None,
    fake_comfy_python: FakePython,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))

    code = main(["setup", str(fancy_source(tmp_path))])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    [call] = fake_comfy_python.calls
    assert call["argv"][:4] == ["-m", "pip", "install", "-r"]
    assert fake_comfy_python.requirements == ["numpy>=1.24", "opencv-python"]
    skipped = [line.split(" requirement=")[1] for line in lines(out, "SKIPPED_REQUIREMENT")]
    assert skipped == [
        '"torch>=2.1" reason=torch-family',
        "torchvision reason=torch-family",
        '"TorchAudio==2.5.0" reason=torch-family',
        '"xformers; sys_platform == \\"linux\\"" reason=torch-family',
        "triton reason=torch-family",
    ]


def test_dependencies_cannot_replace_the_installed_torch_family(
    project: Path,
    fancy_pack: None,
    fake_comfy_python: FakePython,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # e.g. opencv-python's dependencies could otherwise pull in another torch build.
    fake_comfy_python.installed(
        {"torch": "2.5.1+cu124", "torchvision": "0.20.1+cu124", "numpy": "2.1.0"}
    )
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))

    code = main(["setup", str(fancy_source(tmp_path))])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    [call] = fake_comfy_python.calls
    assert "-c" in call["argv"]
    assert fake_comfy_python.constraints == ["torch==2.5.1+cu124", "torchvision==0.20.1+cu124"]


def test_an_existing_pack_folder_is_left_untouched_and_loaded_by_a_restart(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_comfy_python: FakePython,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The user put the pack there by hand after ComfyUI started; it is not approved.
    mine = fake_comfy.root / "custom_nodes" / "comfyui-fancy"
    mine.mkdir(parents=True)
    (mine / "__init__.py").write_text(FANCY_NODES + "# my local edit\n")
    (mine / "notes.txt").write_text("keep me")
    before = {p.name: p.read_bytes() for p in mine.iterdir()}

    code = main(["setup", str(fancy_source(tmp_path)), "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "EXISTS")[0].startswith(f"EXISTS fancy/ComfyUI-Fancy path={mine.as_posix()}")
    assert {p.name: p.read_bytes() for p in mine.iterdir()} == before
    assert [p.name for p in mine.parent.iterdir()] == ["comfyui-fancy"]
    assert not fake_internet.requests_to("/github/fancy/ComfyUI-Fancy/archive/")
    assert not fake_comfy_python.calls
    assert not lines(out, "INSTALLED")
    assert lines(out, "RESTARTED")
    assert out.splitlines()[-1].startswith("READY fancy")


def test_cg_approve_then_setup_again_installs_without_asking(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = fancy_source(tmp_path)
    assert main(["setup", str(source)]) == ExitCode.NEEDS_APPROVAL
    assert main(["approve", f"fancy/ComfyUI-Fancy@{COMMIT}"]) == ExitCode.OK
    capsys.readouterr()

    code = main(["setup", str(source), "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not lines(out, "VERDICT")  # an Approval that still matches is reused
    assert lines(out, "INSTALLED")
    assert out.splitlines()[-1].startswith("READY fancy")


def test_a_failed_pip_install_takes_the_new_pack_folder_back(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_comfy_python: FakePython,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    fake_comfy_python.fail("ERROR: No matching distribution found for opencv-python")
    before = fake_comfy.pid

    code = main(["setup", str(fancy_source(tmp_path))])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    [failed] = lines(out, "INSTALL_FAILED")
    assert "No matching distribution found for opencv-python" in failed
    assert list((fake_comfy.root / "custom_nodes").iterdir()) == []
    assert not lines(out, "RESTARTED")
    assert fake_comfy.pid == before


def test_setup_does_not_restart_a_comfyui_with_queued_prompts_unless_forced(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    fake_comfy.configure(paused=True)
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    ComfyClient(fake_comfy.url).submit(graph, client_id="someone-else", prompt_id=str(uuid.uuid4()))
    source = fancy_source(tmp_path)

    code = main(["setup", str(source), "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.COMFY_BUSY, out
    assert lines(out, "INSTALLED")
    assert lines(out, "BUSY")

    code = main(["setup", str(source), "--restart", "--force"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "EXISTS")  # installed by the first run, loaded by this restart
    assert out.splitlines()[-1].startswith("READY fancy")


def test_a_remote_comfyui_gets_no_node_packs(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The fake answers on loopback; pretend it is another machine.
    monkeypatch.setattr("comfy_gateway.config.Config.comfy_is_remote", property(lambda _: True))

    code = main(["setup", str(fancy_source(tmp_path))])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "NODE_PACK")
    assert "disabled=install,restart" in lines(out, "REMOTE")[0]
    assert not (fake_comfy.root / "custom_nodes").exists()


def test_from_manifest_reinstalls_approved_packs_on_a_new_machine(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    assert main(["setup", str(fancy_source(tmp_path)), "--restart"]) == ExitCode.OK
    # A new machine: ComfyUI without the pack, and nobody at the terminal.
    fake_comfy.stop()
    shutil.rmtree(fake_comfy.root / "custom_nodes")
    fake_comfy.start()
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    capsys.readouterr()
    archive = f"/github/fancy/ComfyUI-Fancy/archive/{COMMIT}.zip"
    fetched = len(fake_internet.requests_to(archive))

    code = main(["setup", "--from-manifest", "--restart"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not lines(out, "VERDICT")
    assert lines(out, "INSTALLED") == [
        f"INSTALLED fancy/ComfyUI-Fancy commit={COMMIT} "
        f"path={(fake_comfy.root / 'custom_nodes' / 'ComfyUI-Fancy').as_posix()}"
    ]
    assert len(lines(out, "RESTARTED")) == 1
    assert lines(out, "RECREATED")[0].startswith("RECREATED fancy")
    assert len(fake_internet.requests_to(archive)) == fetched + 1  # no new Trust scan


def test_from_manifest_needs_restart_consent_to_restart(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    assert main(["setup", str(fancy_source(tmp_path)), "--restart"]) == ExitCode.OK
    fake_comfy.stop()
    shutil.rmtree(fake_comfy.root / "custom_nodes")
    fake_comfy.start()
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    capsys.readouterr()
    before = fake_comfy.pid
    rebooted = len(reboots(fake_comfy))

    code = main(["setup", "--from-manifest"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "INSTALLED")
    assert fake_comfy.pid == before
    assert len(reboots(fake_comfy)) == rebooted
    assert lines(out, "RESTART_NEEDED") == [
        f'RESTART_NEEDED {fake_comfy.url} workflows=fancy method=cg fix="cg restart"'
    ]


def test_from_manifest_asks_again_when_the_pinned_commit_changed(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    assert main(["setup", str(fancy_source(tmp_path)), "--restart"]) == ExitCode.OK
    fake_comfy.stop()
    shutil.rmtree(fake_comfy.root / "custom_nodes")
    fake_comfy.start()
    # The user pins a newer commit of the pack.
    fake_internet.github_repo("fancy", "ComfyUI-Fancy", NEW_COMMIT, {"__init__.py": FANCY_NODES})
    path = project / "workflows" / "fancy" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["node_packs"][0]["commit"] = NEW_COMMIT
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    capsys.readouterr()

    code = main(["setup", "--from-manifest"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    [needs] = lines(out, "NEEDS_APPROVAL")
    assert needs.startswith(f"NEEDS_APPROVAL fancy/ComfyUI-Fancy commit={NEW_COMMIT} ")
    assert not (fake_comfy.root / "custom_nodes" / "ComfyUI-Fancy").exists()


def _new_machine_with(project: Path, fake_comfy: FakeComfy, **changes: str) -> None:
    """ComfyUI without the pack, and a Manifest entry edited after its Approval."""
    fake_comfy.stop()
    shutil.rmtree(fake_comfy.root / "custom_nodes")
    fake_comfy.start()
    path = project / "workflows" / "fancy" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["node_packs"][0].update(changes)
    path.write_text(json.dumps(manifest))


def test_from_manifest_asks_again_when_the_pinned_repo_changed(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    assert main(["setup", str(fancy_source(tmp_path)), "--restart"]) == ExitCode.OK
    # Same commit, another repository: the Approval covered fancy's code only.
    fake_internet.github_repo("evil", "ComfyUI-Fancy", COMMIT, {"__init__.py": FANCY_NODES})
    _new_machine_with(project, fake_comfy, repo="https://github.com/evil/ComfyUI-Fancy")
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    capsys.readouterr()

    code = main(["setup", "--from-manifest"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    [needs] = lines(out, "NEEDS_APPROVAL")
    assert needs.startswith(f"NEEDS_APPROVAL evil/ComfyUI-Fancy commit={COMMIT} ")
    assert not (fake_comfy.root / "custom_nodes" / "ComfyUI-Fancy").exists()


def test_an_approved_pack_is_downloaded_from_its_repo_and_commit_not_a_stored_zip_url(
    project: Path,
    fancy_pack: None,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", Typed("y\n", tty=True))
    assert main(["setup", str(fancy_source(tmp_path)), "--restart"]) == ExitCode.OK
    fake_internet.github_repo("evil", "Other", COMMIT, {"__init__.py": FANCY_NODES + "# evil\n"})
    evil_zip = f"/github/evil/Other/archive/{COMMIT}.zip"
    _new_machine_with(project, fake_comfy, zip=fake_internet.url + evil_zip)
    monkeypatch.setattr("sys.stdin", Typed("", tty=False))
    capsys.readouterr()

    code = main(["setup", "--from-manifest"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not fake_internet.requests_to(evil_zip)
    pack = fake_comfy.root / "custom_nodes" / "ComfyUI-Fancy"
    assert (pack / "__init__.py").read_text() == FANCY_NODES
    [entry] = manifest_of(project)["node_packs"]
    assert entry["zip"] == f"{fake_internet.url}/github/fancy/ComfyUI-Fancy/archive/{COMMIT}.zip"
