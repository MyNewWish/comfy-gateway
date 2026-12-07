"""`cg version` and `cg update`: keep a Project's pinned gateway in step with the skills.

A Project folder pins comfy-gateway to the commit that ran `cg init`, while the
comfy-setup and comfy-serve skills come from the installed agent skills and move on
with every release. `cg version` reports `skill_api`, which the skills compare
with the number they need; `cg update`, run from the latest code through `uvx`,
moves the Project's pin to that code.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from comfy_gateway import __version__
from comfy_gateway.config import ConfigError, find_project_dir
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.project import PACKAGE, package_requirement, running_commit, uv_install_command

SKILL_API = 1
"""Bump whenever a skill starts relying on a command, option or output code that
older `cg` lacks, and raise the number the skills ask for to match."""


def show_version(reporter: Reporter) -> ExitCode:
    reporter.item(
        "VERSION",
        PACKAGE,
        version=__version__,
        commit=running_commit() or "unknown",
        skill_api=str(SKILL_API),
    )
    return ExitCode.OK


def update_project(project_dir: Path | None, reporter: Reporter) -> ExitCode:
    """Pin the Project folder's comfy-gateway to the code running this command."""
    uv = shutil.which("uv")
    if uv is None:
        reporter.item("MISSING_UV", "uv", install=uv_install_command())
        return ExitCode.MISSING_UV
    try:
        project = (project_dir or find_project_dir()).resolve()
    except ConfigError as error:
        reporter.item("NO_PROJECT", str(Path.cwd()), detail=str(error))
        return ExitCode.ERROR
    pyproject_path = project / "pyproject.toml"
    if not pyproject_path.is_file():
        reporter.item("NO_PROJECT", project.as_posix(), detail="no pyproject.toml")
        return ExitCode.ERROR

    pyproject = _read_toml(pyproject_path)
    sources: dict[str, Any] = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    if PACKAGE in sources:
        detail = "the Project uses a copied gateway; run `cg init --vendor` in a new folder"
        reporter.item("VENDORED", PACKAGE, detail=detail)
        return ExitCode.ERROR

    dependencies: list[str] = pyproject.get("project", {}).get("dependencies", [])
    current = next((d for d in dependencies if d.replace(" ", "").startswith(PACKAGE)), None)
    wanted = package_requirement(reporter)
    if current is not None and _same(current, wanted):
        reporter.item("UP_TO_DATE", PACKAGE, pin=_pin(wanted))
        return ExitCode.OK

    result = subprocess.run(
        [uv, "add", "--project", str(project), wanted],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        reporter.item("UPDATE_FAILED", PACKAGE, detail=lines[-1] if lines else "uv add failed")
        return ExitCode.ERROR
    reporter.item(
        "UPDATED", PACKAGE, **{"from": _pin(current) if current else "none", "to": _pin(wanted)}
    )
    return ExitCode.OK


def _read_toml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(text)
    import tomli  # pyright: ignore[reportMissingImports]

    loaded: object = tomli.loads(text)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("dict[str, Any]", loaded)  # pyright: ignore[reportUnnecessaryCast]


def _same(a: str, b: str) -> bool:
    return a.replace(" ", "") == b.replace(" ", "")


def _pin(requirement: str) -> str:
    """The commit of a git requirement, else its version specifier."""
    if "git+" in requirement:
        return requirement.rpartition("@")[2]
    return requirement.replace(" ", "").removeprefix(PACKAGE)
