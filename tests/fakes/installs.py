"""ComfyUI install layouts for discovery tests, built under a temporary discovery root.

Each builder lays out the files discovery looks at (no real ComfyUI) and returns
what `cg doctor` should find: the ComfyUI root, its Python and its launcher.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Install:
    root: Path
    python: Path
    launcher: Path


def _touch(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def portable(discovery_root: Path, name: str = "ComfyUI_windows_portable") -> Install:
    """The official Windows portable build: embedded Python beside run_*.bat files."""
    folder = discovery_root / name
    _touch(folder / "ComfyUI/main.py")
    _touch(folder / "ComfyUI/models/checkpoints/put_checkpoints_here")
    python = _touch(folder / "python_embeded/python.exe")
    _touch(folder / "run_cpu.bat")
    launcher = _touch(folder / "run_nvidia_gpu.bat")
    _touch(folder / "run_nvidia_gpu_fast_fp16_accumulation.bat")
    return Install(folder / "ComfyUI", python, launcher)


def desktop_app(home: Path) -> Install:
    """The ComfyUI Desktop app: its program, and a config.json naming its basePath."""
    base = home / "Documents/ComfyUI"
    _touch(base / "models/checkpoints/put_checkpoints_here")
    _touch(base / "custom_nodes/.keep")
    python = _touch(_venv_python(base / ".venv"))
    launcher = _touch(home / "AppData/Local/Programs/@comfyorgcomfyui-electron/ComfyUI.exe")
    _touch(
        home / "AppData/Roaming/ComfyUI/config.json",
        json.dumps({"installState": "installed", "basePath": str(base)}),
    )
    return Install(base, python, launcher)


def windows_shortcut(path: Path, target: Path) -> Path:
    """A real `.lnk` file (Windows only), made the way Explorer makes one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:CG_LNK); "
        "$s.TargetPath = $env:CG_TARGET; $s.WorkingDirectory = $env:CG_DIR; $s.Save()"
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "CG_LNK": str(path),
            "CG_TARGET": str(target),
            "CG_DIR": str(target.parent),
        },
    )
    return path


def venv_checkout(discovery_root: Path, name: str = "ComfyUI") -> Install:
    """A git checkout of ComfyUI with its own venv and a start script."""
    folder = discovery_root / name
    _touch(folder / "main.py")
    _touch(folder / "requirements.txt")
    python = _touch(_venv_python(folder / "venv"))
    script = "run_gpu.bat" if sys.platform == "win32" else "run_gpu.sh"
    launcher = _touch(folder / script)
    return Install(folder, python, launcher)


PORTABLE_FOLDER = "ComfyUI_windows_portable"


def portable_archive() -> bytes:
    """A stand-in for the portable release's `.7z` (a zip; the fake `7z` unpacks it)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in (
            "ComfyUI/main.py",
            "ComfyUI/models/checkpoints/put_checkpoints_here",
            "python_embeded/python.exe",
            "run_cpu.bat",
            "run_nvidia_gpu.bat",
            "README_VERY_IMPORTANT.txt",
        ):
            archive.writestr(f"{PORTABLE_FOLDER}/{path}", f"fake {path}\n" * 50)
    return buffer.getvalue()
