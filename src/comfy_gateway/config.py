"""Config: the Project folder's `.env`, its layout and the Data folder.

This is the only module that reads secrets. Settings in the process environment
override the `.env` file, but secrets come only from `.env`; empty values count
as unset. Base URLs of outside
services and the ComfyUI discovery roots are overridable so tests can point
them at local fakes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

ENV_FILE = ".env"
DEFAULT_DATA_DIR = "data"
WORKFLOWS_DIR = "workflows"
FIXTURES_DIR = "fixtures"
SECRET_NAMES = ("HF_TOKEN", "CIVITAI_TOKEN", "GATEWAY_API_KEY")
"""Read only from `.env`, never from the process environment."""

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
DEFAULT_GITHUB_URL = "https://github.com"
DEFAULT_GITHUB_API_URL = "https://api.github.com"
DEFAULT_MANAGER_DB_URL = "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main"
DEFAULT_REGISTRY_URL = "https://api.comfy.org"


class ConfigError(Exception):
    """The Project folder or its `.env` cannot be used."""


@dataclass(frozen=True)
class Config:
    project_dir: Path
    data_dir: Path
    comfy_url: str | None
    comfy_root: Path | None
    comfy_python: Path | None
    comfy_launcher: str | None
    hf_endpoint: str
    github_url: str
    github_api_url: str
    manager_db_url: str
    registry_url: str
    discovery_roots: tuple[Path, ...] | None
    """Folders searched for ComfyUI installs; None means the platform defaults."""
    _secrets: Mapping[str, str] = field(repr=False, compare=False)
    allowed_input_dirs: tuple[Path, ...] = ()
    """`ALLOWED_INPUT_DIRS`: the only folders local input paths may come from."""

    @classmethod
    def load(cls, project_dir: Path | None = None) -> Config:
        """Load the Project folder at `project_dir`, `CG_PROJECT_DIR`, or above the cwd."""
        project = (project_dir or _find_project_dir()).resolve()
        env_path = project / ENV_FILE
        if not env_path.is_file():
            raise ConfigError(f"no {ENV_FILE} in {project}; create a Project folder with `cg init`")
        file_values = parse_env(env_path.read_text(encoding="utf-8"))
        values = {**file_values, **os.environ}

        def get(name: str) -> str | None:
            value = values.get(name, "").strip()
            return value or None

        def url(name: str, default: str) -> str:
            return (get(name) or default).rstrip("/")

        def path(name: str) -> Path | None:
            value = get(name)
            return Path(value) if value else None

        roots = get("CG_DISCOVERY_ROOTS")
        allowed = get("ALLOWED_INPUT_DIRS")
        return cls(
            project_dir=project,
            data_dir=project / (get("CG_DATA_DIR") or DEFAULT_DATA_DIR),
            comfy_url=get("COMFY_URL"),
            comfy_root=path("COMFY_ROOT"),
            comfy_python=path("COMFY_PYTHON"),
            comfy_launcher=get("COMFY_LAUNCHER"),
            hf_endpoint=url("HF_ENDPOINT", DEFAULT_HF_ENDPOINT),
            github_url=url("CG_GITHUB_URL", DEFAULT_GITHUB_URL),
            github_api_url=url("CG_GITHUB_API_URL", DEFAULT_GITHUB_API_URL),
            manager_db_url=url("CG_MANAGER_DB_URL", DEFAULT_MANAGER_DB_URL),
            registry_url=url("CG_REGISTRY_URL", DEFAULT_REGISTRY_URL),
            discovery_roots=(
                tuple(Path(p) for p in roots.split(os.pathsep) if p) if roots else None
            ),
            _secrets={
                name: value for name in SECRET_NAMES if (value := file_values.get(name, "").strip())
            },
            allowed_input_dirs=(
                tuple(project / p for p in allowed.split(os.pathsep) if p) if allowed else ()
            ),
        )

    def secret(self, name: str) -> str | None:
        """A secret's value, for code that sends it to its own host. Never print it."""
        if name not in SECRET_NAMES:
            raise KeyError(f"{name} is not a secret")
        return self._secrets.get(name)

    @property
    def workflows_dir(self) -> Path:
        return self.project_dir / WORKFLOWS_DIR

    @property
    def fixtures_dir(self) -> Path:
        return self.project_dir / FIXTURES_DIR

    @property
    def inputs_dir(self) -> Path:
        return self.data_dir / "inputs"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def test_runs_dir(self) -> Path:
        return self.data_dir / "test-runs"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"


def _find_project_dir() -> Path:
    named = os.environ.get("CG_PROJECT_DIR", "").strip()
    if named:
        return Path(named)
    cwd = Path.cwd().resolve()
    for folder in (cwd, *cwd.parents):
        if (folder / ENV_FILE).is_file():
            return folder
    raise ConfigError(
        f"not inside a Project folder (no {ENV_FILE} in {cwd} or above); "
        "create one with `cg init <dir>`"
    )


def parse_env(text: str) -> dict[str, str]:
    """Parse `.env` text: `KEY=value`, optional `export`, quotes and `#` comments."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value[0] in value[1:]:
            value = value[1 : value.index(value[0], 1)]
        else:
            value = value.split(" #", 1)[0].strip()
        values[key] = value
    return values
