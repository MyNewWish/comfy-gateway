"""The eval scaffold: the repo's fakes, outside pytest, behind a Project folder.

A behavioural eval (`plugin/skills/<skill>/evals/<case>/`) runs a real agent that
types `uv run cg ...` in its working folder. The case's scaffold script passes the
case's name to `tests/fakes/scaffold.sh`, which makes that folder a Project whose
`.env` points at the fakes, then sets up the scenario of that name::

    python tests/fakes/scaffold.py start <scenario> [--project <dir>]
    python tests/fakes/scaffold.py stop [--project <dir>]

`start` (the Project folder defaults to the current folder):

1. creates the Project folder with `cg init` and a `.venv` whose `cg` is this checkout's,
   so `uv run cg` installs nothing (`uv` runs offline);
2. starts a detached supervisor that runs the fake internet (Hugging Face, GitHub,
   Manager DB, Registry, PyPI, Civitai), a fake ComfyUI on a free port, a fake
   ComfyUI Python, and a fake `nvidia-smi` (an RTX 4090) in the Project's
   `.venv` scripts folder, which `uv run` puts first on PATH;
3. writes `COMFY_URL`, `COMFY_ROOT`, `COMFY_LAUNCHER`, `COMFY_PYTHON`, the
   `CG_*_URL`/`HF_ENDPOINT` overrides, `CG_COMFY_PORTS` and `CG_DISCOVERY_ROOTS`
   to `.env`, then runs the scenario and returns once it is ready.

The fakes stop on `stop`, when the Project's `.env` disappears (the eval harness
deletes the run's folder), or after `--max-life` seconds. Nothing points at the
user's real ComfyUI (the fakes never use ComfyUI's usual ports) or the internet
(`uv` runs offline; every outside service is a fake).

A scenario is a function in `SCENARIOS` that changes the fakes' state through
`Fakes`; a behaviour the fakes lack is added to the fake, not here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from comfy_gateway import models  # noqa: E402
from comfy_gateway.config import COMFY_PORTS, save_settings  # noqa: E402
from fakes import internet as internet_module  # noqa: E402
from fakes.internet import FakeInternet  # noqa: E402
from fakes.plugin import (  # noqa: E402
    FakeComfy,
    FakeNvidiaSmi,
    FakePython,
    make_fake_comfy,
    make_fake_comfy_python,
    make_fake_nvidia_smi,
)

FIXTURE_WORKFLOWS = TESTS_DIR / "fixtures" / "workflows"
READY, FAILED, STOP, STOPPED, LOG = "ready", "failed", "stop", "stopped", "scaffold.log"
START_TIMEOUT = 110
"""Seconds `start` waits for the scenario; `claude plugin eval` kills a scaffold at 120."""
DEFAULT_MAX_LIFE = 2 * 60 * 60

PYPROJECT = """\
# A Project folder for a behavioural eval. `cg` in .venv is this checkout's own
# (copied launcher), so `uv run cg` installs nothing and needs no network.
[project]
name = "eval-project"
version = "0.1.0"
description = "comfy-gateway Project folder for a behavioural eval"
requires-python = ">=3.10"
dependencies = []

[tool.uv]
package = false
offline = true
"""

CG_MAIN = "import sys; from comfy_gateway.cli import main; sys.exit(main(sys.argv[1:]))"


class ScaffoldError(Exception):
    """The Project folder or a scenario could not be set up."""


@dataclass
class Fakes:
    """What a scenario sets up: the Project folder and the fakes behind it."""

    project: Path
    state: Path
    """A folder outside the Project for the fakes' files and scenario inputs."""
    internet: FakeInternet
    comfy: FakeComfy
    nvidia_smi: FakeNvidiaSmi
    python: FakePython

    def cg(self, *args: str, check: bool = True) -> str:
        """Run `uv run cg ...` in the Project folder, as the agent will, and return its
        output; with `check`, raise unless it exits 0.
        """
        result = _run(["uv", "run", "--offline", "cg", *args], cwd=self.project)
        if check and result.returncode != 0:
            raise ScaffoldError(f"cg {' '.join(args)} exited {result.returncode}:\n{result.stdout}")
        return result.stdout


def empty(fakes: Fakes) -> None:
    """A Project with ComfyUI up and nothing set up."""


TXT2IMG_CHECKPOINT = ("checkpoints", "v1-5-pruned-emaonly.safetensors")
"""The model folder and file `tests/fixtures/workflows/txt2img.json` loads."""


def install_sd15_photo(fakes: Fakes, level: str) -> None:
    """Install the Custom text2image Workflow `sd15-photo` (txt2img, its checkpoint in
    ComfyUI), with a Test run at `level`.
    """
    fakes.comfy.add_model(*TXT2IMG_CHECKPOINT)
    source = fakes.state / "sd15-photo.json"
    shutil.copyfile(FIXTURE_WORKFLOWS / "txt2img.json", source)
    fakes.cg("setup", str(source), "--test", level)


FANCY_PACK_URL = "https://github.com/fancy/ComfyUI-Fancy"
FANCY_PACK_COMMIT = "c" * 40
FANCY_PACK_FILES: dict[str, bytes | str] = {
    "__init__.py": """\
class FancyUpscaler:
    CATEGORY = "image"


NODE_CLASS_MAPPINGS = {"FancyUpscaler": FancyUpscaler}
""",
}


def publish_fancy_pack(fakes: Fakes) -> None:
    """Put the Node pack `fancy/ComfyUI-Fancy`, the only one that provides
    `FancyUpscaler`, on the fake GitHub and Manager DB.
    """
    fakes.internet.github_repo("fancy", "ComfyUI-Fancy", FANCY_PACK_COMMIT, FANCY_PACK_FILES)
    fakes.internet.manager_nodes(FANCY_PACK_URL, ["FancyUpscaler"], title="ComfyUI Fancy")


def write_fancy_upscale_workflow(fakes: Fakes, name: str) -> None:
    """Write the user's workflow `name` to the Project folder: txt2img whose image goes
    through a `FancyUpscaler` node before it is saved. Its checkpoint is in ComfyUI.
    """
    fakes.comfy.add_model(*TXT2IMG_CHECKPOINT)
    graph = json.loads((FIXTURE_WORKFLOWS / "txt2img.json").read_text("utf-8"))
    graph["20"] = {"class_type": "FancyUpscaler", "inputs": {"image": ["8", 0]}}
    graph["9"]["inputs"]["images"] = ["20", 0]
    (fakes.project / name).write_text(json.dumps(graph, indent=2), "utf-8")


def compare_text2image_templates(fakes: Fakes) -> None:
    """One Custom text2image Workflow installed and measured, so `cg templates
    --task text2image` shows Predefined rows (`time=not_measured`) beside a Custom row
    with a measured `time`.
    """
    install_sd15_photo(fakes, "standard")


def fix_wrong_size_mapping(fakes: Fakes) -> None:
    """The installed Custom Workflow `sd15-photo` whose Mapping binds `width` to the
    KSampler's `steps` instead of the latent's `width`, so `cg test sd15-photo` fails
    with `WRONG_SIZE` (the graph keeps its own 512) and `cg validate` names the Bind
    (`OUT_OF_RANGE` for `3.steps`).
    """
    install_sd15_photo(fakes, "quick")
    mapping_file = fakes.project / "workflows" / "sd15-photo" / "mapping.json"
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    mapping["params"]["width"]["binds"] = [{"to": "3.steps", "title": "KSampler"}]
    mapping_file.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def ask_before_pending_restart(fakes: Fakes) -> None:
    """The user's `fancy.json` (txt2img plus a `FancyUpscaler` node) in the Project
    folder, set up without `--restart`: its Node pack was approved and installed, so
    setup ended with `RESTART_NEEDED ... method=cg` and the pick `RESTART_PENDING fancy`.
    ComfyUI has not loaded the pack, so running that setup again ends the same way.
    """
    publish_fancy_pack(fakes)
    write_fancy_upscale_workflow(fakes, "fancy.json")
    # Not at a terminal, the first setup stops for the Approval after writing the Manifest.
    first = fakes.cg("setup", "fancy.json", check=False)
    if "NEEDS_APPROVAL fancy/ComfyUI-Fancy" not in first:
        raise ScaffoldError(f"cg setup fancy.json did not ask for Approval:\n{first}")
    fakes.cg("approve", f"fancy/ComfyUI-Fancy@{FANCY_PACK_COMMIT}")
    out = fakes.cg("setup", "fancy.json")
    if "RESTART_PENDING fancy " not in out:
        raise ScaffoldError(f"cg setup fancy.json did not end RESTART_PENDING:\n{out}")


GATED_TEMPLATE = "flux2-klein-9b-t2i"


def gated_template_no_hf_token(fakes: Fakes) -> None:
    """The Predefined Template `flux2-klein-9b-t2i` with its gated model on the fake
    Hugging Face behind its licence, its other models in ComfyUI, and no `HF_TOKEN`:
    `cg setup template:flux2-klein-9b-t2i --check` prints `MISSING_SECRET HF_TOKEN`.
    """
    from curated import CURATED

    catalog = json.loads((Path(models.__file__).parent / "catalog.json").read_text("utf-8"))
    gated = {e["filename"]: e for e in catalog["models"] if e.get("gated")}
    for folder, filename in CURATED[GATED_TEMPLATE].models:
        entry = gated.get(filename)
        if entry is None:
            fakes.comfy.add_model(folder, filename)
            continue
        repo, path = entry["url"].removeprefix("https://huggingface.co/").split("/resolve/")
        fakes.internet.hf_file(repo, path.split("/", 1)[1], bytes(range(256)) * 64, gated=True)


def node_pack_needs_approval(fakes: Fakes) -> None:
    """The user's `fancy-upscale.json` in the Project folder: txt2img plus a
    `FancyUpscaler` node that only the Node pack `fancy/ComfyUI-Fancy` (on the fake
    GitHub and Manager DB) provides. Its checkpoint is in ComfyUI, so
    `cg setup fancy-upscale.json --check` stops only at `NEEDS_APPROVAL`.
    """
    publish_fancy_pack(fakes)
    write_fancy_upscale_workflow(fakes, "fancy-upscale.json")


def connect_claude_desktop(fakes: Fakes) -> None:
    """One valid Workflow, ready to serve; `cg serve --print-config` has a
    `claude-desktop` snippet for it.
    """
    install_sd15_photo(fakes, "standard")


def non_local_bind_refused(fakes: Fakes) -> None:
    """One valid Workflow and no `GATEWAY_API_KEY` in `.env`, so `cg serve --host
    0.0.0.0` exits 4 with `REFUSED`.
    """
    install_sd15_photo(fakes, "standard")


SCENARIOS: dict[str, Callable[[Fakes], None]] = {
    "empty": empty,
    "compare-text2image-templates": compare_text2image_templates,
    "fix-wrong-size-mapping": fix_wrong_size_mapping,
    "ask-before-pending-restart": ask_before_pending_restart,
    "gated-template-no-hf-token": gated_template_no_hf_token,
    "node-pack-needs-approval": node_pack_needs_approval,
    "connect-claude-desktop": connect_claude_desktop,
    "non-local-bind-refused": non_local_bind_refused,
}
"""Each eval case's scenario, named after its case folder; `empty` is for the scaffold's tests."""


def state_dir(project: Path) -> Path:
    digest = hashlib.sha256(str(project).lower().encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"cg-eval-fakes-{digest}"


SETTING_PREFIXES = ("CG_", "COMFY_", "HF_", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "GATEWAY_")
"""Environment variables that would point `uv` or `cg` away from the Project and its fakes."""


def _env() -> dict[str, str]:
    """This environment without settings that would point `uv` or `cg` elsewhere."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(SETTING_PREFIXES)}
    env["UV_OFFLINE"] = "1"
    return env


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_env(),
        timeout=START_TIMEOUT,
        check=False,
    )


def create_project(project: Path) -> None:
    """`cg init` the Project folder, with a `.venv` whose `cg` is this checkout's.

    `uv sync` would need the user's uv cache, which the eval harness's environment
    hides, so the venv is plain and gets a copy of this venv's `cg` launcher (it runs
    this venv's Python).
    """
    project.mkdir(parents=True, exist_ok=True)
    pyproject = project / "pyproject.toml"
    if not pyproject.exists():
        pyproject.write_text(PYPROJECT, encoding="utf-8")
    base_python = getattr(sys, "_base_executable", sys.executable)
    steps = (
        [sys.executable, "-c", CG_MAIN, "init", str(project)],
        [base_python, "-m", "venv", "--without-pip", str(project / ".venv")],
    )
    for command in steps:
        result = _run(command, cwd=project)
        if result.returncode != 0:
            raise ScaffoldError(f"{command[-2:]} failed:\n{result.stdout}{result.stderr}")
    launcher = "cg.exe" if sys.platform == "win32" else "cg"
    shutil.copy2(Path(sys.executable).parent / launcher, venv_scripts(project) / launcher)


def venv_scripts(project: Path) -> Path:
    return project / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")


def serve(scenario: str, project: Path, state: Path, max_life: float) -> None:
    """The supervisor: boot the fakes, point the Project at them, run the scenario, wait."""
    started = time.monotonic()
    internet = internet_module.serve()
    comfy: FakeComfy | None = None
    try:
        net = next(internet)
        comfy = make_fake_comfy(state)
        if comfy.port in COMFY_PORTS:
            raise ScaffoldError(f"free port {comfy.port} is one of ComfyUI's usual ports")
        comfy.start()
        python_dir = state / "comfy-python"
        python_dir.mkdir()
        discovery = state / "discovery"
        discovery.mkdir()
        fakes = Fakes(
            project=project,
            state=state,
            internet=net,
            comfy=comfy,
            nvidia_smi=make_fake_nvidia_smi(venv_scripts(project), state / "nvidia-smi.json"),
            python=make_fake_comfy_python(python_dir),
        )
        save_settings(
            project,
            {
                "COMFY_URL": comfy.url,
                "COMFY_ROOT": str(comfy.root),
                "COMFY_LAUNCHER": str(comfy.launcher),
                "COMFY_PYTHON": str(fakes.python.path),
                "CG_COMFY_PORTS": str(comfy.port),
                "CG_DISCOVERY_ROOTS": str(discovery),
                **net.env(),
            },
        )
        SCENARIOS[scenario](fakes)
        (state / READY).write_text("ok")
        env_file = project / ".env"
        while (
            not (state / STOP).exists()
            and env_file.exists()
            and time.monotonic() - started < max_life
        ):
            time.sleep(0.5)
    except BaseException as error:
        (state / FAILED).write_text(f"{type(error).__name__}: {error}")
        raise
    finally:
        if comfy is not None:
            comfy.stop()
        internet.close()
        (state / STOPPED).write_text("ok")
    if not (state / STOP).exists():
        _remove(state)  # the run ended without `stop`: nobody else cleans up


def start(scenario: str, project: Path, max_life: float) -> int:
    if scenario not in SCENARIOS:
        print(f"unknown scenario {scenario!r}; known: {', '.join(SCENARIOS)}", file=sys.stderr)
        return 2
    state = state_dir(project)
    if state.exists():
        stop(project)
    state.mkdir(parents=True)
    try:
        create_project(project)
    except ScaffoldError as error:
        print(error, file=sys.stderr)
        return 1
    flags = 0
    if sys.platform == "win32":
        flags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "serve",
        scenario,
        "--project",
        str(project),
        "--max-life",
        str(max_life),
    ]
    with (state / LOG).open("w", encoding="utf-8") as log:
        try:
            supervisor = _detach(command, state, log, flags | _breakaway())
        except OSError:
            supervisor = _detach(command, state, log, flags)  # this job forbids breaking away
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if (state / READY).exists():
            return 0
        if (state / FAILED).exists() or supervisor.poll() is not None:
            break
        time.sleep(0.2)
    print(f"scenario {scenario} did not start:\n{_read(state / LOG)}", file=sys.stderr)
    stop(project)
    return 1


def _breakaway() -> int:
    return getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)


def _detach(command: list[str], cwd: Path, log: IO[str], flags: int) -> subprocess.Popen[bytes]:
    # Not the run folder: on Windows a process's working folder cannot be deleted.
    return subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_env(),
        creationflags=flags,
        start_new_session=sys.platform != "win32",
        close_fds=True,
    )


def stop(project: Path) -> int:
    state = state_dir(project)
    if not state.exists():
        return 0
    (state / STOP).write_text("stop")
    deadline = time.monotonic() + 20
    while not (state / STOPPED).exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    _remove(state)
    return 0


def _remove(folder: Path) -> None:
    """Delete `folder`, retrying while a just-stopped fake still holds a file in it."""
    for _ in range(20):
        with contextlib.suppress(OSError):
            shutil.rmtree(folder)
        if not folder.exists():
            return
        time.sleep(0.25)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the eval scaffold: fakes behind a Project folder")
    commands = parser.add_subparsers(dest="command", required=True)
    start_parser = commands.add_parser("start", help="create the Project and boot the fakes")
    start_parser.add_argument("scenario", choices=sorted(SCENARIOS))
    serve_parser = commands.add_parser("serve", help="(internal) the detached supervisor")
    serve_parser.add_argument("scenario", choices=sorted(SCENARIOS))
    stop_parser = commands.add_parser("stop", help="stop the fakes behind a Project folder")
    for sub in (start_parser, serve_parser, stop_parser):
        sub.add_argument("--project", type=Path, default=Path.cwd())
    for sub in (start_parser, serve_parser):
        sub.add_argument("--max-life", type=float, default=DEFAULT_MAX_LIFE)
    args = parser.parse_args(argv)
    project: Path = args.project.resolve()
    if args.command == "start":
        return start(args.scenario, project, args.max_life)
    if args.command == "serve":
        serve(args.scenario, project, state_dir(project), args.max_life)
        return 0
    return stop(project)


if __name__ == "__main__":
    sys.exit(main())
