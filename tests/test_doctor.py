import json
import sys
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.config import parse_env
from comfy_gateway.output import ExitCode
from fakes import installs
from fakes.plugin import FakeComfy, FakeNvidiaSmi, free_port


@pytest.fixture
def discovery(project_dir: Path) -> Path:
    """The (only) discovery root the project's `.env` names."""
    root = project_dir.parent / "discovery"
    root.mkdir()
    return root


def doctor(project: Path, *args: str) -> int:
    return main(["doctor", "--project", str(project), *args])


def saved(project: Path) -> dict[str, str]:
    return parse_env((project / ".env").read_text())


def write_settings(project: Path, **settings: str) -> None:
    env = {**saved(project), **settings}
    (project / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))


def output(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_discovers_a_portable_install(project_dir: Path, discovery: Path) -> None:
    install = installs.portable(discovery)

    doctor(project_dir)

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_PYTHON"]) == install.python
    assert Path(env["COMFY_LAUNCHER"]) == install.launcher
    assert env["COMFY_URL"] == "http://127.0.0.1:8188"


def test_discovers_the_desktop_app_from_its_config(project_dir: Path, discovery: Path) -> None:
    install = installs.desktop_app(discovery)

    doctor(project_dir)

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_PYTHON"]) == install.python
    assert Path(env["COMFY_LAUNCHER"]) == install.launcher
    assert env["COMFY_URL"] == "http://127.0.0.1:8000"


def test_discovers_a_checkout_with_its_own_venv(project_dir: Path, discovery: Path) -> None:
    install = installs.venv_checkout(discovery)

    doctor(project_dir)

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_PYTHON"]) == install.python
    assert Path(env["COMFY_LAUNCHER"]) == install.launcher
    assert env["COMFY_URL"] == "http://127.0.0.1:8188"


def test_a_checkout_without_a_start_script_is_launched_through_main_py(
    project_dir: Path, discovery: Path
) -> None:
    install = installs.venv_checkout(discovery)
    install.launcher.unlink()

    doctor(project_dir)

    assert Path(saved(project_dir)["COMFY_LAUNCHER"]) == install.root / "main.py"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcuts")
def test_a_desktop_shortcut_to_an_install_becomes_its_launcher(
    project_dir: Path, discovery: Path
) -> None:
    install = installs.portable(discovery)
    target = install.launcher.parent / "run_nvidia_gpu_fast_fp16_accumulation.bat"
    shortcut = installs.windows_shortcut(discovery / "Desktop" / "My ComfyUI.lnk", target)

    doctor(project_dir)

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_LAUNCHER"]) == shortcut


def test_an_answering_comfyui_is_up(
    project_dir: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = doctor(project_dir)

    assert code == ExitCode.OK
    assert f"COMFY up url={fake_comfy.url} version=0.3.75" in output(capsys)


def test_a_timing_out_comfyui_is_busy_not_down(
    project_dir: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.configure(stall=True)

    code = doctor(project_dir)

    assert code == ExitCode.OK
    assert f"COMFY busy url={fake_comfy.url}" in output(capsys)


def test_a_refused_comfyui_is_down(project_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    url = f"http://127.0.0.1:{free_port()}"
    write_settings(project_dir, COMFY_URL=url)

    code = doctor(project_dir)

    assert code == ExitCode.COMFY_DOWN
    assert f"COMFY down url={url}" in output(capsys)


def test_results_are_written_to_env_once(
    project_dir: Path, discovery: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    installs.portable(discovery)
    doctor(project_dir)
    first = (project_dir / ".env").read_text()
    capsys.readouterr()

    doctor(project_dir)

    assert (project_dir / ".env").read_text() == first
    assert not [line for line in output(capsys) if line.startswith("SAVED")]


def test_a_working_saved_comfyui_is_not_searched_for_again(
    project_dir: Path, discovery: Path, fake_comfy: FakeComfy, tmp_path: Path
) -> None:
    mine = installs.portable(tmp_path / "elsewhere")
    write_settings(project_dir, COMFY_ROOT=str(mine.root))
    installs.portable(discovery)

    doctor(project_dir)

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == mine.root
    assert env["COMFY_URL"] == fake_comfy.url


def test_rediscovers_when_the_saved_url_stops_responding(
    project_dir: Path, discovery: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    dead = f"http://127.0.0.1:{free_port()}"
    write_settings(project_dir, COMFY_URL=dead, COMFY_ROOT=str(discovery / "moved-away"))
    install = installs.portable(discovery)

    code = doctor(project_dir)

    env = saved(project_dir)
    assert code == ExitCode.OK
    assert env["COMFY_URL"] == fake_comfy.url
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_LAUNCHER"]) == install.launcher
    assert f"COMFY up url={fake_comfy.url} version=0.3.75" in output(capsys)


def test_rediscover_flag_searches_even_when_the_saved_comfyui_works(
    project_dir: Path, discovery: Path, fake_comfy: FakeComfy, tmp_path: Path
) -> None:
    old = installs.portable(tmp_path / "elsewhere")
    write_settings(project_dir, COMFY_ROOT=str(old.root), COMFY_PYTHON=str(old.python))
    install = installs.venv_checkout(discovery)

    doctor(project_dir, "--rediscover")

    env = saved(project_dir)
    assert Path(env["COMFY_ROOT"]) == install.root
    assert Path(env["COMFY_PYTHON"]) == install.python
    assert env["COMFY_URL"] == fake_comfy.url


def test_reports_the_nvidia_gpu(
    project_dir: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = doctor(project_dir)

    assert code == ExitCode.OK
    assert 'GPU "NVIDIA GeForce RTX 4090" vram_gb=24.0 driver=581.57 compute_cap=8.9' in output(
        capsys
    )


def test_outside_a_project_doctor_reports_no_project_like_every_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = doctor(tmp_path)

    assert code == ExitCode.ERROR
    [line] = output(capsys)
    assert line.startswith("NO_PROJECT - detail=")


def test_each_workflow_is_rated_for_the_gpus_vram(
    project_dir: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gib = 1024**3
    manifests = {
        "small": {"models": [{"filename": "a.safetensors", "size": 2 * gib}]},
        "medium": {"models": [{"filename": "b.safetensors", "size": 22 * gib}]},
        "huge": {"models": [{"filename": "c.safetensors", "size": gib}], "min_vram_gb": 48},
        "empty": {"models": []},
    }
    for workflow, manifest in manifests.items():
        folder = project_dir / "workflows" / workflow
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(manifest))

    code = doctor(project_dir)

    assert code == ExitCode.OK
    assert [line for line in output(capsys) if line.startswith("VRAM ")] == [
        "VRAM huge need_gb=48 gpu_gb=24 rating=insufficient",
        "VRAM medium need_gb=25.3 gpu_gb=24 rating=tight",
        "VRAM small need_gb=2.3 gpu_gb=24 rating=ok",
    ]


def test_each_nvidia_gpu_is_reported(
    project_dir: Path, fake_nvidia_smi: FakeNvidiaSmi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_nvidia_smi.set_gpus(
        {
            "name": "NVIDIA GeForce RTX 3060",
            "memory.total": 12288,
            "driver_version": "560.94",
            "compute_cap": "8.6",
        },
        {
            "name": "NVIDIA GeForce RTX 4090",
            "memory.total": 24564,
            "driver_version": "560.94",
            "compute_cap": "8.9",
        },
    )

    doctor(project_dir)

    gpus = [line for line in output(capsys) if line.startswith("GPU ")]
    assert gpus == [
        'GPU "NVIDIA GeForce RTX 3060" vram_gb=12.0 driver=560.94 compute_cap=8.6',
        'GPU "NVIDIA GeForce RTX 4090" vram_gb=24.0 driver=560.94 compute_cap=8.9',
    ]


def test_no_nvidia_gpu_warns_untested_without_blocking(
    project_dir: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_nvidia_smi.fail()

    code = doctor(project_dir)

    assert code == ExitCode.OK
    warnings = [line for line in output(capsys) if line.startswith("WARN gpu")]
    assert len(warnings) == 1
    assert "untested" in warnings[0]


def test_no_install_found_is_reported(
    project_dir: Path, discovery: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doctor(project_dir)

    assert any(line.startswith("NOT_FOUND comfyui") for line in output(capsys))
    assert "COMFY_ROOT" not in saved(project_dir)


REMOTE_URL = "http://comfy.invalid:8188"


def test_remote_comfyui_disables_install_and_restart_with_a_message(
    project_dir: Path, discovery: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_settings(project_dir, COMFY_URL=REMOTE_URL)

    doctor(project_dir)

    remote = [line for line in output(capsys) if line.startswith("REMOTE ")]
    assert len(remote) == 1
    assert remote[0].startswith(f"REMOTE {REMOTE_URL} disabled=install,download,restart note=")
    assert "by hand" in remote[0]


def test_remote_comfyui_is_never_replaced_by_a_local_one(
    project_dir: Path,
    discovery: Path,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_settings(project_dir, COMFY_URL=REMOTE_URL)
    installs.portable(discovery)
    before = (project_dir / ".env").read_text()

    code = doctor(project_dir, "--rediscover")

    lines = output(capsys)
    assert code == ExitCode.COMFY_DOWN
    assert f"COMFY down url={REMOTE_URL}" in lines
    assert (project_dir / ".env").read_text() == before
    assert not [line for line in lines if line.startswith(("FOUND", "GPU "))]
