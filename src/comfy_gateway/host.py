"""ComfyHost: finding ComfyUI installs on this machine and probing its GPU.

Ported from IV Studio's launcher (`comfylauncher.js`) and hardware check
(`hardware.js`). This is the only module that spawns processes.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

DEFAULT_PORT = 8188
KILL_GRACE = 10.0
"""Seconds a stopped ComfyUI has to exit after SIGTERM before it is killed."""
DESKTOP_PORT = 8000
VENV_NAMES = ("venv", ".venv", "env")


@dataclass(frozen=True)
class Install:
    """A ComfyUI install: where its models live, its Python and what starts it."""

    kind: str
    """portable, desktop, venv or checkout (no venv of its own)."""
    root: Path
    python: Path | None
    launcher: Path | None

    @property
    def default_url(self) -> str:
        port = DESKTOP_PORT if self.kind == "desktop" else DEFAULT_PORT
        return f"http://127.0.0.1:{port}"


@dataclass(frozen=True)
class Gpu:
    name: str
    vram_mib: int
    driver: str | None
    compute_cap: str | None


NVIDIA_QUERY = (
    "--query-gpu=name,memory.total,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
)


def probe_gpus() -> list[Gpu]:
    """This machine's NVIDIA GPUs, from nvidia-smi; empty when it is missing or fails."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    try:
        result = subprocess.run(
            [smi, *NVIDIA_QUERY],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus: list[Gpu] = []
    for line in result.stdout.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2 or not fields[1].isdigit() or int(fields[1]) <= 0:
            continue
        name, vram, driver, cap = [*fields, "", ""][:4]
        gpus.append(Gpu(name, int(vram), driver or None, cap if re.match(r"^\d", cap) else None))
    return gpus


class UnpackError(Exception):
    """An archive could not be unpacked; the message says why."""


def unpack_archive(archive: Path, into: Path) -> None:
    """Unpack a `.7z` with 7-Zip, else with the `tar` (libarchive) Windows ships."""
    seven = shutil.which("7z") or shutil.which("7za")
    if seven is None and sys.platform == "win32":
        programs = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)")]
        found = [Path(p) / "7-Zip" / "7z.exe" for p in programs if p]
        seven = next((str(p) for p in found if p.is_file()), None)
    if seven is not None:
        command = [seven, "x", "-y", f"-o{into}", str(archive)]
    else:
        tar = shutil.which("tar")
        if tar is None:
            raise UnpackError(f"neither 7-Zip nor tar found to unpack {archive.name}")
        command = [tar, "-xf", str(archive), "-C", str(into)]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as error:
        raise UnpackError(f"cannot run {command[0]}: {error}") from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
        raise UnpackError(f"{Path(command[0]).name} failed on {archive.name}: {detail[0]}")


class LaunchError(Exception):
    """ComfyUI could not be started; the message says why."""


def launch(launcher: str, python: Path | None, console_log: Path) -> subprocess.Popen[bytes] | None:
    """Start ComfyUI through its launcher, its console appended to `console_log`.

    The launcher is what `cg doctor` saved as COMFY_LAUNCHER: a start script, ComfyUI's
    `main.py` (run with `python`), an executable, or a Windows shortcut. A shortcut is
    opened through the shell, so its console cannot be captured and None is returned.
    ComfyUI runs in its own process group and outlives the gateway.
    """
    path = Path(launcher)
    if not path.exists():
        raise LaunchError(f"COMFY_LAUNCHER {launcher} does not exist; run `cg doctor`")
    suffix = path.suffix.lower()
    if suffix == ".lnk":
        if sys.platform != "win32":
            raise LaunchError(f"cannot open the Windows shortcut {launcher} here")
        os.startfile(str(path))  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
        return None
    if suffix == ".py":
        if python is None:
            raise LaunchError(f"COMFY_PYTHON is needed to run {launcher}; run `cg doctor`")
        command = [str(python), str(path)]
    elif suffix == ".sh":
        command = ["sh", str(path)]
    else:
        command = [str(path)]
    console_log.parent.mkdir(parents=True, exist_ok=True)
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
        subprocess, "CREATE_NO_WINDOW", 0
    )
    with console_log.open("ab") as log:
        try:
            return subprocess.Popen(
                command,
                cwd=path.parent,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                start_new_session=sys.platform != "win32",
            )
        except OSError as error:
            raise LaunchError(f"cannot run {launcher}: {error}") from error


def disk_free(folder: Path) -> int:
    """Free bytes on the drive holding `folder` (0 when it cannot be read)."""
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return 0


def listening_pids(port: int) -> list[int]:
    """Processes listening on this machine's TCP `port` (ComfyUI, to stop it)."""
    if sys.platform == "win32":
        return _netstat_pids(port)
    lsof = shutil.which("lsof")
    if lsof is not None:
        out = _output([lsof, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"])
        return sorted({int(p) for p in out.split() if p.isdigit()})
    return _proc_pids(port)


def _output(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout


def _netstat_pids(port: int) -> list[int]:
    """Listening rows have no foreign address (`0.0.0.0:0`, `[::]:0`); state names are localised."""
    pids: set[int] = set()
    for line in _output(["netstat", "-ano", "-p", "TCP"]).splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0].upper() != "TCP":
            continue
        local, foreign, pid = fields[1], fields[2], fields[-1]
        if local.rpartition(":")[2] == str(port) and foreign.endswith(":0") and pid.isdigit():
            pids.add(int(pid))
    pids.discard(0)
    return sorted(pids)


def _proc_pids(port: int) -> list[int]:
    """Linux without lsof: listening sockets in /proc/net/tcp*, owners from /proc/*/fd."""
    inodes: set[str] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) > 9 and fields[3] == "0A" and int(fields[1].split(":")[1], 16) == port:
                inodes.add(fields[9])
    pids: set[int] = set()
    for proc in _children(Path("/proc")) if inodes else []:
        if not proc.name.isdigit():
            continue
        try:
            links = [str(fd.readlink()) for fd in (proc / "fd").iterdir()]
        except OSError:
            continue
        if any(link.startswith("socket:[") and link[8:-1] in inodes for link in links):
            pids.add(int(proc.name))
    return sorted(pids)


@dataclass(frozen=True)
class Process:
    """A running process, as much of it as this platform shows."""

    pid: int
    parent: int | None
    executable: Path | None
    args: tuple[str, ...]
    cwd: Path | None = None
    """Unknown on Windows, which keeps other processes' working directories private."""


LINEAGE_DEPTH = 3
"""How far up from the listening process to look: past a venv's launcher or a start script."""
INSTALL_DEPTH = 4
"""How many folders above a process's file an install root may sit (`.venv/Scripts/python.exe`)."""


def running_install(port: int) -> tuple[int, Install] | None:
    """The install behind the ComfyUI listening on this machine's `port`, and its pid."""
    pids = listening_pids(port)
    if not pids:
        return None
    processes = process_table()
    for pid in pids:
        install = install_of(pid, processes)
        if install is not None:
            return pid, install
    return None


def install_of(pid: int, processes: Mapping[int, Process]) -> Install | None:
    """Work back from a process, then its parents, to the ComfyUI install it runs from.

    A process names its install through the `main.py` it runs, or the Python it runs
    with (an embedded or venv Python sits inside or beside the install). On Windows a
    venv's `python.exe` starts the base interpreter, so the listener's parent counts too.
    """
    seen: set[int] = set()
    current = processes.get(pid)
    for _ in range(LINEAGE_DEPTH):
        if current is None or current.pid in seen:
            return None
        seen.add(current.pid)
        for path in _paths_of(current):
            install = _install_above(path)
            if install is not None:
                return install
        current = None if current.parent is None else processes.get(current.parent)
    return None


def _paths_of(process: Process) -> list[Path]:
    paths: list[Path] = []
    for arg in process.args[1:]:
        path = Path(arg)
        if path.name.lower() != "main.py":
            continue
        if not path.is_absolute():
            if process.cwd is None:
                continue
            path = process.cwd / path
        paths.append(path)
    if process.args and Path(process.args[0]).is_absolute():
        paths.append(Path(process.args[0]))
    if process.executable is not None:
        paths.append(process.executable)
    return paths


def _install_above(path: Path) -> Install | None:
    for folder in list(path.parents)[:INSTALL_DEPTH]:
        install = _install_in(folder)
        if install is not None:
            return install
    return None


def process_table() -> dict[int, Process]:
    """Every process this user can see, by pid (empty when the platform will not say)."""
    if sys.platform == "win32":
        return _cim_processes()
    if Path("/proc/self").is_dir():
        return _proc_processes()
    return _ps_processes()


def _cim_processes() -> dict[int, Process]:
    script = (
        "Get-CimInstance Win32_Process | "
        "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine | "
        "ConvertTo-Json -Compress"
    )
    out = _output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script])
    try:
        rows: object = json.loads(out) if out.strip() else []
    except json.JSONDecodeError:
        return {}
    if isinstance(rows, dict):
        rows = [cast("dict[str, object]", rows)]
    processes: dict[int, Process] = {}
    for row in cast("list[dict[str, object]]", rows if isinstance(rows, list) else []):
        pid, parent = row.get("ProcessId"), row.get("ParentProcessId")
        if not isinstance(pid, int):
            continue
        exe, command = row.get("ExecutablePath"), row.get("CommandLine")
        processes[pid] = Process(
            pid,
            parent if isinstance(parent, int) else None,
            Path(exe) if isinstance(exe, str) and exe else None,
            split_command_line(command) if isinstance(command, str) else (),
        )
    return processes


def split_command_line(command: str) -> tuple[str, ...]:
    """A Windows command line as its arguments: quoted runs kept whole, quotes dropped."""
    return tuple(quoted or bare for quoted, bare in re.findall(r'"([^"]*)"|(\S+)', command))


def _proc_processes() -> dict[int, Process]:
    processes: dict[int, Process] = {}
    for proc in _children(Path("/proc")):
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_text()
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        fields = stat.rpartition(")")[2].split()
        parent = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None
        processes[int(proc.name)] = Process(
            int(proc.name),
            parent,
            _readlink(proc / "exe"),
            tuple(a.decode(errors="replace") for a in args if a),
            _readlink(proc / "cwd"),
        )
    return processes


def _readlink(link: Path) -> Path | None:
    try:
        return link.readlink()
    except OSError:
        return None


def _ps_processes() -> dict[int, Process]:
    processes: dict[int, Process] = {}
    for line in _output(["ps", "-axo", "pid=,ppid=,args="]).splitlines():
        fields = line.split()
        if len(fields) < 3 or not (fields[0].isdigit() and fields[1].isdigit()):
            continue
        args = tuple(fields[2:])
        exe = Path(args[0]) if Path(args[0]).is_absolute() else None
        processes[int(fields[0])] = Process(int(fields[0]), int(fields[1]), exe, args)
    return processes


def kill_tree(pid: int) -> None:
    """Stop a process and the processes it started (ComfyUI and its workers)."""
    if sys.platform == "win32":
        _output(["taskkill", "/PID", str(pid), "/T", "/F"])
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + KILL_GRACE
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.1)
    with contextlib.suppress(OSError):
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def _children(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.is_dir())
    except OSError:
        return []


def _files(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.is_file())
    except OSError:
        return []


@dataclass(frozen=True)
class SearchPlaces:
    folders: tuple[Path, ...]
    """Folders whose `*comfy*` subfolders may be installs (drives, home, Downloads, ...)."""
    homes: tuple[Path, ...]
    """Home folders holding the Desktop app's config, program and shortcuts."""


def search_places(roots: tuple[Path, ...] | None) -> SearchPlaces:
    """Overridden roots stand for both kinds of place; otherwise the platform's usual ones."""
    if roots is not None:
        return SearchPlaces(roots, roots)
    home = Path.home()
    if sys.platform == "win32":
        drives = tuple(Path(f"{letter}:\\") for letter in "CDEFGH")
        return SearchPlaces((*drives, home, home / "Downloads"), (home,))
    return SearchPlaces((home, home / "Downloads", home / "ai", Path("/opt")), (home,))


def discover(places: SearchPlaces) -> list[Install]:
    """Every ComfyUI install found in the search places, best first."""
    found: list[Install] = []

    def add(install: Install | None) -> None:
        if install is not None and all(i.root != install.root for i in found):
            found.append(install)

    for home in places.homes:
        add(_desktop_app(home))
    for root in places.folders:
        for folder in _children(root):
            if "comfy" in folder.name.lower():
                add(_install_in(folder))
    if sys.platform == "win32":
        found = _with_shortcuts(found, places.homes)
    return found


def _with_shortcuts(installs: list[Install], homes: tuple[Path, ...]) -> list[Install]:
    """A shortcut that starts an install is how its user starts it, with their own flags."""
    shortcuts = [lnk for home in homes for lnk in _shortcut_files(home)]
    targets = _shortcut_targets(shortcuts) if shortcuts and installs else {}
    result: list[Install] = []
    for install in installs:
        folder = install.root.parent if install.kind == "portable" else install.root
        for shortcut, target in targets.items():
            if target == install.launcher or target.is_relative_to(folder):
                install = replace(install, launcher=shortcut)
                break
        result.append(install)
    return result


def _shortcut_files(home: Path) -> list[Path]:
    start_menu = home / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs"
    folders = [home / "Desktop", home / "OneDrive/Desktop", start_menu]
    folders += [d for d in _children(start_menu) if "comfy" in d.name.lower()]
    return [
        f
        for folder in folders
        for f in _files(folder)
        if f.suffix.lower() == ".lnk" and "comfy" in f.name.lower()
    ]


def _shortcut_targets(shortcuts: list[Path]) -> dict[Path, Path]:
    """Each Windows shortcut's target, read through the Windows shell in one PowerShell call."""
    script = (
        "$sh = New-Object -ComObject WScript.Shell; "
        "$env:CG_SHORTCUTS -split [IO.Path]::PathSeparator | "
        "ForEach-Object { $sh.CreateShortcut($_).TargetPath }"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={**os.environ, "CG_SHORTCUTS": os.pathsep.join(map(str, shortcuts))},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    targets = result.stdout.splitlines()
    if len(targets) != len(shortcuts):
        return {}
    return {
        lnk: Path(target.strip())
        for lnk, target in zip(shortcuts, targets, strict=True)
        if target.strip()
    }


def _desktop_configs(home: Path) -> list[Path]:
    configs = [
        home / "AppData/Roaming/ComfyUI/config.json",
        home / "Library/Application Support/ComfyUI/config.json",
        home / ".config/ComfyUI/config.json",
    ]
    appdata = os.environ.get("APPDATA")
    if appdata and home == Path.home():
        configs.insert(0, Path(appdata) / "ComfyUI/config.json")
    return configs


def _desktop_programs(home: Path) -> list[Path]:
    programs = [
        home / "AppData/Local/Programs" / sub / "ComfyUI.exe"
        for sub in ("@comfyorgcomfyui-electron", "ComfyUI")
    ]
    programs.append(home / "Applications/ComfyUI.app")
    if home == Path.home():
        local = os.environ.get("LOCALAPPDATA")
        if local:
            programs[:0] = [
                Path(local) / "Programs" / sub / "ComfyUI.exe"
                for sub in ("@comfyorgcomfyui-electron", "ComfyUI")
            ]
        programs.append(Path("/Applications/ComfyUI.app"))
    return programs


def _desktop_app(home: Path) -> Install | None:
    """The Desktop app keeps ComfyUI's models, venv and node packs at its config's basePath."""
    for config in _desktop_configs(home):
        try:
            base = json.loads(config.read_text(encoding="utf-8")).get("basePath")
        except (OSError, ValueError, AttributeError):
            continue
        if not isinstance(base, str) or not Path(base).is_dir():
            continue
        root = Path(base)
        program = next((p for p in _desktop_programs(home) if p.exists()), None)
        return Install("desktop", root, _venv_python(root, (".venv",)), program)
    return None


def _install_in(folder: Path) -> Install | None:
    portable_python = folder / "python_embeded" / "python.exe"
    if (folder / "ComfyUI" / "main.py").is_file() and portable_python.is_file():
        return Install("portable", folder / "ComfyUI", portable_python, _best_bat(folder))
    for root in (folder, folder / "ComfyUI"):
        main = root / "main.py"
        if main.is_file():
            # a git checkout: its venv sits in it or beside it
            python = _venv_python(root, VENV_NAMES) or _venv_python(root.parent, VENV_NAMES)
            launcher = _best_script(root) or main
            return Install("venv" if python else "checkout", root, python, launcher)
    return None


def _best_script(folder: Path) -> Path | None:
    """A start script carries the user's own flags: GPU ones first, CPU-only last."""
    if sys.platform == "win32":
        return _best_bat(folder)
    scripts = [p for p in _files(folder) if p.suffix.lower() == ".sh"]
    scripts.sort(key=lambda p: (_bat_rank(p.name), p.name))
    return scripts[0] if scripts else None


def _venv_python(folder: Path, names: tuple[str, ...]) -> Path | None:
    layouts = ("Scripts/python.exe", "bin/python")
    if sys.platform != "win32":
        layouts = layouts[::-1]
    for name in names:
        for layout in layouts:
            python = folder / name / layout
            if python.is_file():
                return python
    return None


def _bat_rank(name: str) -> int:
    lower = name.lower()
    if lower == "run_nvidia_gpu.bat":
        return 0
    if "gpu" in lower:
        return 1
    if "cpu" in lower:
        return 3
    return 2


def _best_bat(folder: Path) -> Path | None:
    bats = [p for p in _files(folder) if re.search(r"\.(bat|cmd)$", p.name, re.IGNORECASE)]
    bats.sort(key=lambda p: (_bat_rank(p.name), p.name))
    return bats[0] if bats else None
