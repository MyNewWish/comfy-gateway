"""NodeInstaller: a Node pack from its zip pinned to a commit, requirements by ComfyUI's Python.

- The zip is GitHub's archive of the pinned commit (`{CG_GITHUB_URL}/o/n/archive/<commit>.zip`),
  unpacked next to its destination and moved into `custom_nodes/<name>` only once
  complete. Members that would land outside the folder are refused.
- An existing `custom_nodes/<name>` folder is never touched: not replaced, not
  updated, not deleted.
- `requirements.txt` is installed with ComfyUI's own Python (`COMFY_PYTHON -m pip
  install -r`), minus the torch family: ComfyUI's torch build matches its CUDA, and
  a pack pinning another one would break it. Nested `-r` / `-c` files are skipped.
  pip also gets a constraints file pinning the torch-family packages installed
  in that Python, so no dependency can upgrade or replace them either.
- Nothing in the pack is run by the gateway (no `install.py`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

from comfy_gateway.fetcher import DownloadError, download

TORCH_FAMILY = frozenset(
    {"torch", "torchvision", "torchaudio", "xformers", "triton", "triton-windows"}
)
"""Packages ComfyUI's install owns; never installed for a Node pack."""
PIP_TIMEOUT = 1800.0
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


class InstallError(Exception):
    """The pack could not be installed; nothing was left in custom_nodes."""


@dataclass(frozen=True)
class Requirements:
    kept: list[str]
    skipped: list[tuple[str, str]]
    """(requirement line, reason)."""


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def split_requirements(text: str) -> Requirements:
    """The lines to give pip, and the ones skipped (torch family, nested files)."""
    kept: list[str] = []
    skipped: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r", "-c", "--requirement", "--constraint")):
            skipped.append((line, "nested-file"))
            continue
        match = _NAME.match(line)
        if match is not None and not line.startswith("-") and normalize(match[1]) in TORCH_FAMILY:
            skipped.append((line, "torch-family"))
            continue
        kept.append(line)
    return Requirements(kept, skipped)


def zip_url(github_url: str, owner: str, name: str, commit: str) -> str:
    return f"{github_url}/{owner}/{name}/archive/{commit}.zip"


def existing_folder(custom_nodes: Path, name: str) -> Path | None:
    """The pack's folder if custom_nodes already has it (any letter case)."""
    if not custom_nodes.is_dir():
        return None
    wanted = name.lower()
    for child in custom_nodes.iterdir():
        if child.is_dir() and child.name.lower() == wanted:
            return child
    return None


def unpack_pack(url: str, target: Path, work: Path) -> dict[str, bytes]:
    """Download the zip into `work` and unpack it as `target`, which must not exist.

    Returns `{"requirements.txt": <bytes>}` when the pack has one, else `{}`.
    """
    if target.exists():
        raise InstallError(f"{target} exists; it is never replaced")
    archive = work / "pack.zip"
    try:
        download(url, archive, sha256=None)
    except DownloadError as error:
        raise InstallError(f"cannot download {url}: {error}") from error
    staging = target.parent / f".cg-partial-{target.name}"
    if staging.exists():
        shutil.rmtree(staging)
    extra: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(archive) as pack:
            for member in pack.infolist():
                parts = PurePosixPath(member.filename).parts[1:]  # strip <name>-<commit>/
                if not parts:
                    continue
                if any(p in ("..", "") for p in parts) or PurePosixPath(*parts).is_absolute():
                    raise InstallError(f"{url} has a file outside its folder: {member.filename}")
                dest = staging.joinpath(*parts)
                if member.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = pack.read(member)
                dest.write_bytes(data)
                if parts == ("requirements.txt",):
                    extra["requirements.txt"] = data
        staging.mkdir(parents=True, exist_ok=True)
        staging.rename(target)
    except zipfile.BadZipFile as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise InstallError(f"{url} is not a zip file") from error
    except (InstallError, OSError):
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return extra


def installed_torch_family(python: Path) -> dict[str, str]:
    """The torch-family packages in ComfyUI's Python, name -> version (`pip list`)."""
    command = [str(python), "-m", "pip", "list", "--format=json", "--disable-pip-version-check"]
    result = _run(python, command, timeout=120.0)
    if result.returncode != 0:
        raise InstallError(f"cannot list the packages of {python}: {_last_words(result)}")
    try:
        listed: Any = json.loads(result.stdout or "[]")
    except json.JSONDecodeError as error:
        raise InstallError(f"cannot read `pip list` of {python}") from error
    found: dict[str, str] = {}
    for item in cast(list[Any], listed) if isinstance(listed, list) else []:
        if not isinstance(item, dict):
            continue
        package = cast(dict[str, Any], item)
        name, version = package.get("name"), package.get("version")
        if isinstance(name, str) and isinstance(version, str) and normalize(name) in TORCH_FAMILY:
            found[name] = version
    return found


def pip_install(python: Path, lines: list[str], log: Path) -> None:
    """`python -m pip install -r <lines> -c <installed torch family>`.

    The constraints pin every torch-family package ComfyUI's Python has at its
    installed version, so no dependency of a requirement can upgrade or replace
    it. Raises InstallError with pip's last words.
    """
    pinned = installed_torch_family(python)
    with tempfile.TemporaryDirectory(prefix="cg-pip-") as tmp:
        requirements = Path(tmp) / "requirements.txt"
        requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(pinned.items())),
            encoding="utf-8",
        )
        command = [
            str(python),
            *("-m", "pip", "install", "-r", str(requirements), "-c", str(constraints)),
        ]
        result = _run(python, command, timeout=PIP_TIMEOUT)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as out:
        out.write(f"$ {' '.join(command)}\n{result.stdout}{result.stderr}\n")
    if result.returncode != 0:
        raise InstallError(f"pip failed ({result.returncode}): {_last_words(result)}")


def _run(python: Path, command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise InstallError(f"cannot run {python}: {error}") from error


def _last_words(result: subprocess.CompletedProcess[str]) -> str:
    return ((result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"])[0]
