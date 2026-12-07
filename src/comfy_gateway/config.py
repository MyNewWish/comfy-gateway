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
from urllib.parse import urlsplit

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
DEFAULT_PYPI_URL = "https://pypi.org"
DEFAULT_CIVITAI_URL = "https://civitai.com"
COMFY_PORTS = (8188, 8000, 8189, 8190, 8001, 8288)
"""ComfyUI's default, the Desktop app's, and the next ones launchers (or a second copy) pick."""
DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8100
DOWNLOADERS = ("builtin", "hf")
"""`CG_DOWNLOADER`: the built-in Fetcher, or `huggingface_hub` for files on Hugging Face."""
DEFAULT_DOWNLOAD_WORKERS = 16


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
    comfy_ports: tuple[int, ...]
    """Local ports scanned for a running ComfyUI when the saved URL does not answer."""
    _secrets: Mapping[str, str] = field(repr=False, compare=False)
    allowed_input_dirs: tuple[Path, ...] = ()
    """`ALLOWED_INPUT_DIRS`: the only folders local input paths may come from."""
    serve_host: str = DEFAULT_SERVE_HOST
    """`CG_HOST`: the address `cg serve` binds; anything but loopback needs GATEWAY_API_KEY."""
    serve_port: int = DEFAULT_SERVE_PORT
    """`CG_PORT`: the port `cg serve` listens on."""
    comfy_autostart: bool = True
    """`COMFY_AUTOSTART`: `cg serve` launches a local ComfyUI that is down (`false` turns off)."""
    pypi_url: str = DEFAULT_PYPI_URL
    """`CG_PYPI_URL`: PyPI, asked whether a Node pack's requirements exist (Trust reports)."""
    civitai_url: str = DEFAULT_CIVITAI_URL
    """`CG_CIVITAI_URL`: Civitai, the only site `CIVITAI_TOKEN` is sent to."""
    mcp_tools: str = "generic"
    """`MCP_TOOLS`: `generic` (list/describe/run tools) or `per_workflow` (a tool per Workflow)."""
    downloader: str = "builtin"
    """`CG_DOWNLOADER`: `builtin` (the Fetcher) or `hf` (`huggingface_hub` for Hugging Face files).

    `cg setup --downloader` overrides it for one run."""
    download_workers: int = DEFAULT_DOWNLOAD_WORKERS
    """`CG_DOWNLOAD_WORKERS`: ranged pieces the built-in Fetcher downloads at once."""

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
        ports = get("CG_COMFY_PORTS")
        try:
            comfy_ports = (
                tuple(int(p) for p in ports.split(",") if p.strip()) if ports else COMFY_PORTS
            )
        except ValueError:
            raise ConfigError(
                f"CG_COMFY_PORTS must be comma-separated port numbers: {ports}"
            ) from None
        serve_port = get("CG_PORT")
        mcp_tools = (get("MCP_TOOLS") or "generic").lower()
        if mcp_tools not in ("generic", "per_workflow"):
            raise ConfigError(f"MCP_TOOLS must be generic or per_workflow: {mcp_tools}")
        if serve_port is not None and not serve_port.isdigit():
            raise ConfigError(f"CG_PORT must be a port number: {serve_port}")
        downloader = (get("CG_DOWNLOADER") or "builtin").lower()
        if downloader not in DOWNLOADERS:
            raise ConfigError(f"CG_DOWNLOADER must be builtin or hf: {downloader}")
        workers = get("CG_DOWNLOAD_WORKERS") or str(DEFAULT_DOWNLOAD_WORKERS)
        if not workers.isdigit() or int(workers) < 1:
            raise ConfigError(f"CG_DOWNLOAD_WORKERS must be a positive number: {workers}")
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
            comfy_ports=comfy_ports,
            _secrets={
                name: value for name in SECRET_NAMES if (value := file_values.get(name, "").strip())
            },
            allowed_input_dirs=(
                tuple(project / p for p in allowed.split(os.pathsep) if p) if allowed else ()
            ),
            serve_host=get("CG_HOST") or DEFAULT_SERVE_HOST,
            serve_port=int(serve_port) if serve_port else DEFAULT_SERVE_PORT,
            comfy_autostart=(get("COMFY_AUTOSTART") or "true").lower()
            not in ("false", "0", "no", "off"),
            pypi_url=url("CG_PYPI_URL", DEFAULT_PYPI_URL),
            civitai_url=url("CG_CIVITAI_URL", DEFAULT_CIVITAI_URL),
            mcp_tools=mcp_tools,
            downloader=downloader,
            download_workers=int(workers),
        )

    def secret(self, name: str) -> str | None:
        """A secret's value, for code that sends it to its own host. Never print it."""
        if name not in SECRET_NAMES:
            raise KeyError(f"{name} is not a secret")
        return self._secrets.get(name)

    @property
    def comfy_is_remote(self) -> bool:
        """ComfyUI runs on another machine: installs, downloads and restarts are disabled.

        Commands that would change ComfyUI's machine report `REMOTE_DISABLED` instead.
        """
        return self.comfy_url is not None and not is_local_url(self.comfy_url)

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


REMOTE_DISABLED = (
    "ComfyUI runs on another machine (COMFY_URL): serving and testing work, but installing "
    "models and node packs and restarting ComfyUI are disabled; do those by hand on that "
    "machine, then run `cg doctor` again"
)
NO_COMFY_URL = "COMFY_URL is not set; run `cg doctor`"


def is_local_url(url: str) -> bool:
    """Whether `url` names this machine."""
    host = (urlsplit(url).hostname or "").lower()
    return host in ("localhost", "::1", "0.0.0.0") or host.startswith("127.")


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


def save_settings(project_dir: Path, settings: Mapping[str, str]) -> list[str]:
    """Write settings into the Project folder's `.env`, keeping every other line.

    A setting replaces its existing line, else its commented-out placeholder
    (`# KEY=`), else is appended. Returns the names whose value changed; an
    unchanged `.env` is not rewritten. Never used for secrets.
    """
    if any(name in SECRET_NAMES for name in settings):
        raise KeyError("secrets are written by the user, never by the gateway")
    env_path = project_dir / ENV_FILE
    text = env_path.read_text(encoding="utf-8")
    current = parse_env(text)
    changed = [name for name, value in settings.items() if current.get(name) != value]
    if not changed:
        return []
    lines = text.splitlines()
    for name in changed:
        line = f"{name}={_env_value(settings[name])}"
        index = _setting_line(lines, name, commented=False)
        if index is None:
            index = _setting_line(lines, name, commented=True)
        if index is None:
            lines.append(line)
        else:
            lines[index] = line
    with env_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return changed


def _setting_line(lines: list[str], name: str, *, commented: bool) -> int | None:
    for index, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("#") != commented:
            continue
        line = line.lstrip("#").strip()
        key = line.partition("=")[0].removeprefix("export ").strip()
        if "=" in line and key == name:
            return index
    return None


def _env_value(value: str) -> str:
    if value and not any(c.isspace() or c in "#'\"" for c in value):
        return value
    return f'"{value}"'
