"""Scaffolding a Project folder (`cg init`)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any

import comfy_gateway
from comfy_gateway import __version__, jsonfile
from comfy_gateway.config import (
    DEFAULT_DATA_DIR,
    ENV_FILE,
    FIXTURES_DIR,
    SECRET_NAMES,
    WORKFLOWS_DIR,
)
from comfy_gateway.output import ExitCode, Reporter

PACKAGE = "comfy-gateway"
REPO_URL = "https://github.com/MyNewWish/comfy-gateway"
VENDOR_DIR = "vendor/comfy-gateway"

UV_INSTALL_WINDOWS = (
    'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
)
UV_INSTALL_POSIX = "curl -LsSf https://astral.sh/uv/install.sh | sh"

ENV_TEMPLATE = """\
# comfy-gateway settings. Secrets live only in .env: never commit it.

# Data folder for inputs, outputs, Test runs, logs and Trust reports.
# Relative paths are relative to this file.
CG_DATA_DIR={data_dir}

# ComfyUI location; `cg doctor` fills these in.
# COMFY_URL=
# COMFY_ROOT=
# COMFY_PYTHON=
# COMFY_LAUNCHER=

# Folders clients may pass local input paths from, separated by the OS path
# separator (; on Windows, : elsewhere). Unset: URLs and base64 only.
# ALLOWED_INPUT_DIRS=

# `cg serve`: address and port (anything but 127.0.0.1 needs GATEWAY_API_KEY),
# and whether to start a local ComfyUI that is down.
# CG_HOST=127.0.0.1
# CG_PORT=8100
# COMFY_AUTOSTART=true

# Model downloads: builtin (parallel ranged pieces) or hf (huggingface_hub for
# files on Hugging Face; needs the extra comfy-gateway[hf]), and how many pieces
# the built-in downloader fetches at once. `cg setup --downloader` overrides it.
# CG_DOWNLOADER=builtin
# CG_DOWNLOAD_WORKERS=16

# Secrets, read only by the gateway's code (never from the shell environment).
{secrets}"""

PYPROJECT_TEMPLATE = """\
[project]
name = "{name}"
version = "0.1.0"
description = "comfy-gateway Project folder"
requires-python = ">=3.10"
dependencies = [{dependency}]

[tool.uv]
package = false
"""

VENDORED_PYPROJECT_TEMPLATE = """\
[project]
name = "{package}"
version = "{version}"
requires-python = ">=3.10"
dependencies = [{dependencies}]

[project.scripts]
cg = "comfy_gateway.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/comfy_gateway"]
"""

SERVE_SH = """\
#!/bin/sh
# Start the comfy-gateway server for this Project folder.
cd "$(dirname "$0")" && exec uv run cg serve "$@"
"""

SERVE_BAT = """\
@echo off
rem Start the comfy-gateway server for this Project folder.
cd /d "%~dp0"
uv run cg serve %*
"""

ENV_READ_COMMANDS = ("cat", "head", "tail", "less", "more", "type", "grep", "rg")
CLAUDE_SETTINGS = {
    "permissions": {
        # Claude Code applies Read deny rules to Grep and Glob too (Grep()/Glob() rules
        # do not exist); shell reads need Bash argument patterns, which are best effort.
        "deny": [
            "Read(./.env)",
            "Read(**/.env)",
            "Read(**/.env.*)",
            *(f"Bash({command} *.env*)" for command in ENV_READ_COMMANDS),
        ]
    }
}


def _env_text(data_dir: str) -> str:
    secrets = "".join(f"{name}=\n" for name in SECRET_NAMES)
    return ENV_TEMPLATE.format(data_dir=data_dir, secrets=secrets)


def uv_install_command() -> str:
    return UV_INSTALL_WINDOWS if sys.platform == "win32" else UV_INSTALL_POSIX


def init_project(
    target: Path, *, data_dir: Path | None, vendor: bool, reporter: Reporter
) -> ExitCode:
    """Create the Project folder at `target`, never overwriting existing files."""
    if shutil.which("uv") is None:
        reporter.item("MISSING_UV", "uv", install=uv_install_command())
        return ExitCode.MISSING_UV

    project = target.resolve()
    data = (data_dir or project / DEFAULT_DATA_DIR).resolve()
    data_inside = data.is_relative_to(project)
    data_setting = data.relative_to(project).as_posix() if data_inside else data.as_posix()

    scaffold = _Scaffold(project, reporter)
    scaffold.directory(WORKFLOWS_DIR)
    scaffold.directory(FIXTURES_DIR)
    if data_inside:
        scaffold.directory(data_setting)
    else:
        _make_dir(data, data.as_posix(), reporter)
    scaffold.file(ENV_FILE, _env_text(data_setting))
    scaffold.file(f"{ENV_FILE}.example", _env_text(DEFAULT_DATA_DIR))
    ignored = [ENV_FILE, ".venv/", "__pycache__/"]
    if data_inside:
        ignored.append(f"/{data_setting}/")
    scaffold.file(".gitignore", "\n".join(ignored) + "\n")
    if vendor:
        scaffold.vendor_package()
        dependency = PACKAGE
    else:
        dependency = package_requirement(reporter)
    pyproject = PYPROJECT_TEMPLATE.format(name=_project_name(project), dependency=f'"{dependency}"')
    if vendor:
        pyproject += f'\n[tool.uv.sources]\n{PACKAGE} = {{ path = "{VENDOR_DIR}" }}\n'
    scaffold.file("pyproject.toml", pyproject)
    scaffold.file("serve.sh", SERVE_SH, executable=True)
    scaffold.file("serve.bat", SERVE_BAT, newline="\r\n")
    scaffold.file(".claude/settings.json", jsonfile.dumps(CLAUDE_SETTINGS))
    reporter.item("OK", project.as_posix())
    return ExitCode.OK


def package_requirement(reporter: Reporter) -> str:
    """The requirement that pins this package: a git commit when known, else the version.

    Pinning the HEAD of a local checkout warns when that commit is not pushed or the
    checkout has uncommitted changes, since the pin would not reproduce this code.
    """
    commit = _installed_commit()
    if commit is None:
        commit = _git("rev-parse", "HEAD")
        if commit:
            if _git("status", "--porcelain", "--untracked-files=no"):
                detail = "uncommitted changes are not in the pinned commit"
                reporter.item("WARN", "pin", commit=commit, detail=detail)
            if not _git("branch", "-r", "--contains", commit):
                reporter.item(
                    "WARN", "pin", commit=commit, detail="not pushed to any remote branch"
                )
    if commit:
        return f"{PACKAGE} @ git+{REPO_URL}@{commit}"
    return f"{PACKAGE}=={__version__}"


def running_commit() -> str | None:
    """The git commit of the comfy-gateway code running now, if known."""
    return _installed_commit() or _git("rev-parse", "HEAD")


def _installed_commit() -> str | None:
    try:
        text = distribution(PACKAGE).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not text:
        return None
    data: dict[str, Any] = json.loads(text)
    vcs_info: dict[str, Any] = data.get("vcs_info") or {}
    commit = vcs_info.get("commit_id")
    return commit if isinstance(commit, str) else None


def _git(*args: str) -> str | None:
    """Output of git run against the checkout this package runs from, or None on failure."""
    git = shutil.which("git")
    if git is None:
        return None
    source = Path(comfy_gateway.__file__).parent
    try:
        result = subprocess.run(
            [git, "-C", str(source), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _project_name(project: Path) -> str:
    name = "".join(c if c.isalnum() else "-" for c in project.name.lower()).strip("-")
    return name or "comfy-gateway-project"


def _make_dir(path: Path, subject: str, reporter: Reporter) -> None:
    if path.is_dir():
        reporter.item("EXISTS", subject)
    else:
        path.mkdir(parents=True)
        reporter.item("CREATED", subject)


class _Scaffold:
    def __init__(self, project: Path, reporter: Reporter) -> None:
        self.project = project
        self.reporter = reporter

    def directory(self, relative: str) -> None:
        _make_dir(self.project / relative, relative, self.reporter)

    def file(
        self, relative: str, content: str, *, newline: str = "\n", executable: bool = False
    ) -> None:
        path = self.project / relative
        if path.exists():
            self.reporter.item("EXISTS", relative)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline=newline) as f:
            f.write(content)
        if executable:
            path.chmod(path.stat().st_mode | 0o111)
        self.reporter.item("CREATED", relative)

    def vendor_package(self) -> None:
        root = self.project / VENDOR_DIR
        if root.exists():
            self.reporter.item("EXISTS", VENDOR_DIR)
            return
        shutil.copytree(
            Path(comfy_gateway.__file__).parent,
            root / "src" / "comfy_gateway",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        dependencies = ", ".join(f'"{req}"' for req in _runtime_requirements())
        (root / "pyproject.toml").write_text(
            VENDORED_PYPROJECT_TEMPLATE.format(
                package=PACKAGE, version=__version__, dependencies=dependencies
            ),
            encoding="utf-8",
            newline="\n",
        )
        self.reporter.item("CREATED", VENDOR_DIR)


def _runtime_requirements() -> list[str]:
    try:
        requires = distribution(PACKAGE).requires or []
    except PackageNotFoundError:
        return []
    return [req for req in requires if "extra ==" not in req]
