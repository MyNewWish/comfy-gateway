"""Pytest fixtures for the fakes at the gateway's process and network boundaries.

- `fake_internet`: Hugging Face, GitHub, Manager DB and Registry on one local server.
- `fake_comfy_launcher`: a fake ComfyUI that is *not* running yet, plus a launcher
  script suitable for `COMFY_LAUNCHER`; for tests of launch, restart and wait.
- `fake_comfy`: a fake ComfyUI already running; stopped at teardown.
- `fake_nvidia_smi`: a fake `nvidia-smi` first on PATH.
- `fake_git`: a fake `git` first on PATH, describing the gateway's own checkout.
- `fake_7z`: a fake `7z` first on PATH that unpacks the zip files tests use as `.7z` archives.
- `fake_comfy_python`: ComfyUI's Python (`COMFY_PYTHON`) that records pip installs.
- `project_dir`: a Project folder whose `.env` points at the fakes that a test also requests.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from fakes import comfy as comfy_module
from fakes import comfy_python as comfy_python_module
from fakes import git as git_module
from fakes import internet as internet_module
from fakes import nvidia_smi as nvidia_smi_module
from fakes import sevenzip as sevenzip_module
from fakes.internet import FakeInternet

FAKES_DIR = Path(__file__).parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_script(path: Path, posix: str, windows: str) -> Path:
    """Write an executable wrapper: `<path>.bat` on Windows, `<path>` elsewhere."""
    if sys.platform == "win32":
        path = path.with_suffix(".bat")
        path.write_text(windows, newline="\r\n")
    else:
        path.write_text(posix, newline="\n")
        path.chmod(0o755)
    return path


@dataclass
class FakeComfy:
    root: Path
    port: int
    launcher: Path
    """A script that starts this fake ComfyUI; set it as COMFY_LAUNCHER."""

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def pid(self) -> int | None:
        """The running fake's pid; None while a (re)launching one has yet to write it."""
        try:
            return int((self.root / comfy_module.PID_FILE).read_text())
        except (OSError, ValueError):
            return None

    def start(self) -> None:
        """Start it as the gateway would, through the launcher script, and wait until up."""
        subprocess.Popen(
            [str(self.launcher)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.wait_until_up()

    def wait_until_up(self, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_up():
                return
            time.sleep(0.1)
        raise TimeoutError(f"fake ComfyUI did not come up on {self.url}")

    def is_up(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/__fake__/requests", timeout=1):
                return True
        except (OSError, urllib.error.URLError):
            return False

    def stop(self) -> None:
        pid = self.pid
        if pid is None:
            return
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while self.is_up() and time.monotonic() < deadline:
            time.sleep(0.05)

    def configure(self, **settings: Any) -> None:
        """Change behaviour: `stall=True` (requests hang, a busy ComfyUI), `exec_delay=<s>`,
        `manager=False`, `paused=True`, `oom_above=<pixels>` (bigger prompts run out of memory).
        """
        request = urllib.request.Request(
            f"{self.url}/__fake__/config",
            data=json.dumps(settings).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5):
            pass

    def requests(self, path: str | None = None) -> list[dict[str, Any]]:
        """Requests the fake has received (method, path, query, json), oldest first."""
        log = self.root / comfy_module.REQUEST_LOG
        text = log.read_text() if log.exists() else ""
        # A line the fake is still writing has no newline yet; it is read next time.
        complete = text[: text.rfind("\n") + 1]
        entries = [json.loads(line) for line in complete.splitlines()]
        return [e for e in entries if path is None or e["path"] == path]

    def add_template(self, name: str, workflow: dict[str, Any]) -> Path:
        """Ship an official template, served as `/templates/<name>.json` like ComfyUI does."""
        path = self.root / comfy_module.TEMPLATES_DIR / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(workflow))
        return path

    def add_model(self, folder: str, name: str, content: bytes = b"weights") -> Path:
        """Put a model file where ComfyUI would list it (e.g. `checkpoints`, `vae`)."""
        path = self.root / "models" / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path


DRIVER_FAILURE = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."


@dataclass
class FakeNvidiaSmi:
    bin_dir: Path
    state_file: Path

    def set_gpus(self, *gpus: dict[str, Any]) -> None:
        """Set the GPUs, keyed by `--query-gpu` field names.

        For example name, memory.total (MiB), driver_version, compute_cap.
        """
        self.state_file.write_text(json.dumps({"gpus": list(gpus)}))

    def fail(self, message: str = DRIVER_FAILURE) -> None:
        self.state_file.write_text(json.dumps({"gpus": [], "exit_code": 9, "error": message}))


@dataclass
class FakeGit:
    state_file: Path

    def set_checkout(
        self, head: str | None, *, dirty: bool = False, remote_branches: list[str] | None = None
    ) -> None:
        """Describe the checkout; `head=None` means "not a git repository"."""
        state = {"head": head, "dirty": dirty, "remote_branches": remote_branches or []}
        self.state_file.write_text(json.dumps(state))


RTX_4090 = {
    "name": "NVIDIA GeForce RTX 4090",
    "memory.total": 24564,
    "memory.used": 1200,
    "memory.free": 23364,
    "driver_version": "581.57",
    "compute_cap": "8.9",
    "uuid": "GPU-00000000-0000-0000-0000-000000004090",
}


@pytest.fixture(autouse=True)
def real_comfyui_is_invisible(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real ComfyUI on this machine's usual ports looks down to every test but the GPU suite.

    Installs default to those ports (8188 for portable, 8000 for Desktop), so `cg
    doctor` probes them even when `CG_COMFY_PORTS` points elsewhere. The fakes
    always listen on free ports, never on these.
    """
    if request.node.get_closest_marker("gpu") is not None:
        return
    from comfy_gateway import comfy_client, doctor, restart
    from comfy_gateway.config import COMFY_PORTS
    from comfy_gateway.server import gateway

    real = comfy_client.health

    def health(url: str, timeout: float = comfy_client.HEALTH_TIMEOUT) -> comfy_client.Health:
        parts = urllib.parse.urlsplit(url)
        if parts.hostname in ("127.0.0.1", "localhost", "::1") and parts.port in COMFY_PORTS:
            return comfy_client.Health(comfy_client.State.DOWN)
        return real(url, timeout)

    for module in (comfy_client, doctor, restart, gateway):
        monkeypatch.setattr(module, "health", health)


@dataclass
class FakeDisk:
    """The free space every drive reports; lower `free` to test the NO_SPACE path."""

    free: int = 1 << 40


@pytest.fixture(autouse=True)
def fake_disk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> FakeDisk:
    """Every test but the GPU suite sees a roomy disk, whatever this machine has free.

    Model plans compare download sizes (tens of GB for the Predefined Templates) with
    free space, so a real disk would make results depend on the machine.
    """
    disk = FakeDisk()
    if request.node.get_closest_marker("gpu") is None:
        from comfy_gateway import host

        monkeypatch.setattr(host, "disk_free", lambda folder: disk.free)
    return disk


class InternetBlocked(OSError):
    """A test tried to reach a host that is not this machine."""


def _is_loopback(address: object) -> bool:
    if not isinstance(address, tuple) or not address:
        return True  # a Unix socket path
    host = str(cast("tuple[object, ...]", address)[0])
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or (mapped is not None and mapped.is_loopback)


@pytest.fixture(autouse=True)
def no_internet(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the GPU suite may leave this machine: nothing else downloads for real.

    Every outside service has a fake on 127.0.0.1, so a connection anywhere else
    is a test that would download real (often huge) files.
    """
    if request.node.get_closest_marker("gpu") is not None:
        return
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if not _is_loopback(address):
            raise InternetBlocked(f"tests must not reach {address!r}; use a fake")
        connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_loopback(address):
            raise InternetBlocked(f"tests must not reach {address!r}; use a fake")
        return connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)


@pytest.fixture
def fake_internet() -> Iterator[FakeInternet]:
    yield from internet_module.serve()


def make_fake_comfy(folder: Path) -> FakeComfy:
    """A fake ComfyUI on a free port, not started, with its root and launcher in `folder`."""
    root = folder / "fake-comfy"
    root.mkdir()
    port = free_port()
    command = f'"{sys.executable}" "{comfy_module.__file__}" --port {port} --root "{root}"'
    launcher = write_script(
        folder / "launch-comfy",
        posix=f"#!/bin/sh\nexec {command}\n",
        windows=f"@echo off\r\n{command}\r\n",
    )
    return FakeComfy(root=root, port=port, launcher=launcher)


def make_fake_nvidia_smi(bin_dir: Path, state: Path) -> FakeNvidiaSmi:
    """A fake `nvidia-smi` in `bin_dir` (put it first on PATH) reporting an RTX 4090."""
    script = nvidia_smi_module.__file__
    write_script(
        bin_dir / "nvidia-smi",
        posix=f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{state}" "$@"\n',
        windows=f'@echo off\r\n"{sys.executable}" "{script}" "{state}" %*\r\n',
    )
    fake = FakeNvidiaSmi(bin_dir, state)
    fake.set_gpus(RTX_4090)
    return fake


def make_fake_comfy_python(bin_dir: Path) -> FakePython:
    """ComfyUI's Python for `COMFY_PYTHON`, written into `bin_dir`."""
    state = bin_dir / "calls.json"
    script = comfy_python_module.__file__
    path = write_script(
        bin_dir / "python",
        posix=f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{state}" "$@"\n',
        windows=f'@echo off\r\n"{sys.executable}" "{script}" "{state}" %*\r\n',
    )
    return FakePython(path, state)


@pytest.fixture
def fake_comfy_launcher(tmp_path: Path) -> Iterator[FakeComfy]:
    fake = make_fake_comfy(tmp_path)
    try:
        yield fake
    finally:
        fake.stop()


@pytest.fixture
def fake_comfy(fake_comfy_launcher: FakeComfy) -> FakeComfy:
    fake_comfy_launcher.start()
    return fake_comfy_launcher


@pytest.fixture
def fake_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeNvidiaSmi:
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return make_fake_nvidia_smi(bin_dir, bin_dir / "nvidia-smi.json")


@pytest.fixture
def fake_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGit:
    bin_dir = tmp_path / "fake-git-bin"
    bin_dir.mkdir()
    state = bin_dir / "git.json"
    script = git_module.__file__
    write_script(
        bin_dir / "git",
        posix=f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{state}" "$@"\n',
        windows=f'@echo off\r\n"{sys.executable}" "{script}" "{state}" %*\r\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    fake = FakeGit(state)
    fake.set_checkout("0" * 40, remote_branches=["origin/main"])
    return fake


@dataclass
class Fake7z:
    log: Path

    @property
    def calls(self) -> list[list[str]]:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [json.loads(line) for line in lines]


@pytest.fixture
def fake_7z(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake7z:
    bin_dir = tmp_path / "fake-7z-bin"
    bin_dir.mkdir()
    log = bin_dir / "7z.log"
    script = sevenzip_module.__file__
    write_script(
        bin_dir / "7z",
        posix=f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{log}" "$@"\n',
        windows=f'@echo off\r\n"{sys.executable}" "{script}" "{log}" %*\r\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return Fake7z(log)


@dataclass
class FakePython:
    """ComfyUI's Python as `COMFY_PYTHON`: records pip installs instead of running them."""

    path: Path
    state_file: Path

    @property
    def calls(self) -> list[dict[str, Any]]:
        if not self.state_file.exists():
            return []
        return json.loads(self.state_file.read_text()).get("calls", [])

    @property
    def requirements(self) -> list[str]:
        """Every requirement line pip was asked to install, across calls."""
        return [
            line.strip()
            for call in self.calls
            for text in call["requirements"].values()
            for line in text.splitlines()
            if line.strip()
        ]

    @property
    def constraints(self) -> list[str]:
        """Every constraint line (`-c` file) pip was given, across calls."""
        return [
            line.strip()
            for call in self.calls
            for text in call.get("constraints", {}).values()
            for line in text.splitlines()
            if line.strip()
        ]

    def installed(self, packages: dict[str, str]) -> None:
        """The packages (name -> version) `pip list` reports as installed."""
        self._update(installed=packages)

    def fail(self, stderr: str = "ERROR: No matching distribution found") -> None:
        self._update(exit_code=1, stderr=stderr)

    def _update(self, **values: Any) -> None:
        state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        state.update(values)
        self.state_file.write_text(json.dumps(state))


@pytest.fixture
def fake_comfy_python(tmp_path: Path) -> FakePython:
    bin_dir = tmp_path / "fake-comfy-python"
    bin_dir.mkdir()
    return make_fake_comfy_python(bin_dir)


@pytest.fixture
def project_dir(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """A minimal Project folder whose `.env` points at whichever fakes the test uses."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "workflows").mkdir()
    # The port scan never reaches a real ComfyUI: only the fake's port, or one nobody uses.
    # Outside services point at a port nobody listens on unless the test uses the fake internet.
    nowhere = f"http://127.0.0.1:{free_port()}"
    env = {
        "CG_DATA_DIR": "data",
        "CG_DISCOVERY_ROOTS": str(tmp_path / "discovery"),
        "CG_COMFY_PORTS": str(free_port()),
        "HF_ENDPOINT": f"{nowhere}/hf",
        "CG_GITHUB_URL": f"{nowhere}/github",
        "CG_GITHUB_API_URL": f"{nowhere}/github-api",
        "CG_MANAGER_DB_URL": f"{nowhere}/manager",
        "CG_REGISTRY_URL": f"{nowhere}/registry",
        "CG_PYPI_URL": f"{nowhere}/pypi-site",
        "CG_CIVITAI_URL": f"{nowhere}/civitai",
    }
    if "fake_internet" in request.fixturenames:
        env.update(request.getfixturevalue("fake_internet").env())
    if "fake_comfy" in request.fixturenames or "fake_comfy_launcher" in request.fixturenames:
        fake: FakeComfy = request.getfixturevalue("fake_comfy_launcher")
        env.update(
            {
                "COMFY_URL": fake.url,
                "COMFY_LAUNCHER": str(fake.launcher),
                "CG_COMFY_PORTS": str(fake.port),
            }
        )
    if "fake_comfy_python" in request.fixturenames:
        python: FakePython = request.getfixturevalue("fake_comfy_python")
        env["COMFY_PYTHON"] = str(python.path)
    (project / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    return project


def which_nvidia_smi() -> str | None:
    """How the gateway must locate nvidia-smi (the fake is a script on Windows)."""
    return shutil.which("nvidia-smi")
