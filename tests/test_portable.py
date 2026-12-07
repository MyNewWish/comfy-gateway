"""`cg doctor` offering, downloading and unpacking the Windows portable ComfyUI."""

import io
import sys
from pathlib import Path

import pytest

from comfy_gateway import portable
from comfy_gateway.cli import main
from comfy_gateway.config import parse_env
from comfy_gateway.fetcher import PIECE_SIZE
from comfy_gateway.output import ExitCode
from fakes import installs
from fakes.internet import FakeInternet, GithubRelease
from fakes.plugin import RTX_4090, Fake7z, FakeNvidiaSmi

DEFAULT = "ComfyUI_windows_portable_nvidia.7z"
CU126 = "ComfyUI_windows_portable_nvidia_cu126.7z"
CU128 = "ComfyUI_windows_portable_nvidia_cu128.7z"
AMD = "ComfyUI_windows_portable_amd.7z"


class Terminal(io.StringIO):
    """Stdin of someone at a terminal, who types `answer`."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the portable offer: patching sys.platform would send the stdlib down Windows-only paths.
    monkeypatch.setattr(portable, "supported", lambda: True)


@pytest.fixture
def discovery(project_dir: Path) -> Path:
    root = project_dir.parent / "discovery"
    root.mkdir()
    return root


@pytest.fixture
def release(fake_internet: FakeInternet) -> GithubRelease:
    archive = installs.portable_archive()
    return fake_internet.github_release(
        "Comfy-Org",
        "ComfyUI",
        "v0.9.2",
        {DEFAULT: archive, CU126: archive, CU128: archive, AMD: b"amd build"},
    )


def doctor(project: Path, *args: str) -> int:
    return main(["doctor", "--project", str(project), *args])


def output(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return capsys.readouterr().out.splitlines()


def starting(lines: list[str], prefix: str) -> list[str]:
    return [line for line in lines if line.startswith(prefix)]


def downloads(net: FakeInternet) -> list[str]:
    return [r.path for r in net.requests_to("/github/") if "/releases/download/" in r.path]


@pytest.mark.usefixtures("windows", "discovery", "fake_nvidia_smi")
def test_offers_the_latest_portable_build_without_installing_it(
    project_dir: Path,
    fake_internet: FakeInternet,
    release: GithubRelease,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = doctor(project_dir)

    lines = output(capsys)
    offers = starting(lines, "OFFER portable ")
    assert len(offers) == 1
    assert f"asset={DEFAULT}" in offers[0]
    assert "version=v0.9.2" in offers[0]
    assert f"sha256={release.assets[DEFAULT].sha256}" in offers[0]
    assert 'confirm="cg doctor --install-portable"' in offers[0]
    assert code == ExitCode.COMFY_DOWN
    assert downloads(fake_internet) == []
    assert "COMFY_ROOT" not in parse_env((project_dir / ".env").read_text())


@pytest.mark.usefixtures("windows", "discovery", "release")
def test_an_older_card_gets_the_cuda_build_that_still_supports_it(
    project_dir: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus({**RTX_4090, "name": "NVIDIA GeForce GTX 1080", "compute_cap": "6.1"})

    doctor(project_dir)

    assert f"asset={CU126}" in starting(output(capsys), "OFFER portable ")[0]


@pytest.mark.usefixtures("windows", "discovery", "release")
def test_a_driver_too_old_for_the_build_is_warned_about(
    project_dir: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus({**RTX_4090, "driver_version": "552.22"})

    doctor(project_dir)

    lines = output(capsys)
    assert f"asset={DEFAULT}" in starting(lines, "OFFER portable ")[0]
    warnings = starting(lines, "WARN driver ")
    assert len(warnings) == 1
    assert "552.22" in warnings[0]


@pytest.mark.usefixtures("windows", "discovery", "fake_nvidia_smi", "release")
def test_a_recent_driver_is_not_warned_about(
    project_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doctor(project_dir)

    assert starting(output(capsys), "WARN driver ") == []


def saved(project: Path) -> dict[str, str]:
    return parse_env((project / ".env").read_text())


@pytest.mark.usefixtures("windows", "fake_nvidia_smi", "fake_7z", "release")
def test_installing_the_portable_build_saves_the_discovered_install(
    project_dir: Path, discovery: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = doctor(project_dir, "--install-portable")

    lines = output(capsys)
    portable = discovery / installs.PORTABLE_FOLDER
    assert f"INSTALLED {portable}" in " ".join(lines)
    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == portable / "ComfyUI"
    assert Path(env["COMFY_PYTHON"]) == portable / "python_embeded" / "python.exe"
    assert Path(env["COMFY_LAUNCHER"]) == portable / "run_nvidia_gpu.bat"
    assert env["COMFY_URL"] == "http://127.0.0.1:8188"
    assert code == ExitCode.COMFY_DOWN  # installed, not started
    assert sorted(p.name for p in discovery.iterdir()) == [installs.PORTABLE_FOLDER]


@pytest.mark.usefixtures("windows", "fake_nvidia_smi", "fake_7z", "release")
def test_a_yes_at_the_terminal_installs(
    project_dir: Path,
    discovery: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "stdin", Terminal("y\n"))

    doctor(project_dir)

    assert "Download " in capsys.readouterr().err
    assert (
        Path(saved(project_dir)["COMFY_ROOT"]) == discovery / installs.PORTABLE_FOLDER / "ComfyUI"
    )


@pytest.mark.usefixtures("windows", "discovery", "fake_nvidia_smi", "fake_7z", "release")
def test_anything_but_yes_at_the_terminal_installs_nothing(
    project_dir: Path, fake_internet: FakeInternet, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", Terminal("\n"))

    doctor(project_dir)

    assert downloads(fake_internet) == []
    assert "COMFY_ROOT" not in saved(project_dir)


@pytest.mark.usefixtures("windows", "fake_nvidia_smi")
def test_a_hash_mismatch_aborts_before_unpacking(
    project_dir: Path,
    discovery: Path,
    fake_internet: FakeInternet,
    fake_7z: Fake7z,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_internet.github_release(
        "Comfy-Org", "ComfyUI", "v0.9.2", {DEFAULT: installs.portable_archive()}, corrupt=True
    )

    code = doctor(project_dir, "--install-portable")

    lines = output(capsys)
    assert code == ExitCode.ERROR
    assert len(starting(lines, f"HASH_MISMATCH {DEFAULT} ")) == 1
    assert fake_7z.calls == []
    assert list(discovery.iterdir()) == []
    assert "COMFY_ROOT" not in saved(project_dir)


@pytest.mark.usefixtures("windows", "fake_nvidia_smi", "fake_7z")
def test_a_broken_download_resumes_where_it_stopped(
    project_dir: Path, discovery: Path, fake_internet: FakeInternet
) -> None:
    archive = installs.portable_archive()
    fake_internet.github_release(
        "Comfy-Org", "ComfyUI", "v0.9.2", {DEFAULT: archive}, cut_after=len(archive) // 2
    )

    doctor(project_dir, "--install-portable")

    fetches = [r for r in fake_internet.requests_to("/github/") if r.path.endswith(DEFAULT)]
    # The first request asks for the first piece; the archive is smaller, so it is one stream.
    assert [r.headers.get("Range") for r in fetches] == [
        f"bytes=0-{PIECE_SIZE - 1}",
        f"bytes={len(archive) // 2}-",
    ]
    assert (discovery / installs.PORTABLE_FOLDER / "ComfyUI" / "main.py").is_file()


@pytest.mark.usefixtures("windows", "discovery", "fake_nvidia_smi", "fake_7z", "release")
def test_installs_into_the_folder_given_with_dest(project_dir: Path, tmp_path: Path) -> None:
    dest = tmp_path / "games"
    dest.mkdir()

    doctor(project_dir, "--install-portable", "--dest", str(dest))

    root = dest / installs.PORTABLE_FOLDER / "ComfyUI"
    assert (root / "main.py").is_file()
    assert Path(saved(project_dir)["COMFY_ROOT"]) == root


@pytest.mark.usefixtures("discovery", "fake_nvidia_smi", "release")
def test_other_platforms_get_install_instructions(
    project_dir: Path,
    fake_internet: FakeInternet,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(portable, "supported", lambda: False)

    doctor(project_dir, "--install-portable")

    lines = output(capsys)
    assert len(starting(lines, "INSTALL_HINT comfyui note=")) == 1
    assert starting(lines, "OFFER ") == []
    assert fake_internet.requests_to("/github") == []
