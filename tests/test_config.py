import os
from pathlib import Path

import pytest

from comfy_gateway.config import Config, ConfigError


@pytest.fixture(autouse=True)
def clean_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [
        "CG_PROJECT_DIR",
        "CG_DATA_DIR",
        "CG_DISCOVERY_ROOTS",
        "CG_GITHUB_URL",
        "CG_GITHUB_API_URL",
        "CG_MANAGER_DB_URL",
        "CG_REGISTRY_URL",
        "HF_ENDPOINT",
        "COMFY_URL",
        "COMFY_ROOT",
        "COMFY_PYTHON",
        "COMFY_LAUNCHER",
        "HF_TOKEN",
        "CIVITAI_TOKEN",
        "GATEWAY_API_KEY",
    ]:
        monkeypatch.delenv(name, raising=False)


def write_env(project: Path, text: str) -> Path:
    project.mkdir(parents=True, exist_ok=True)
    (project / ".env").write_text(text)
    return project


def test_data_folder_is_resolved_relative_to_the_project(tmp_path: Path) -> None:
    project = write_env(tmp_path / "gw", "CG_DATA_DIR=media\n")

    config = Config.load(project)

    assert config.project_dir == project.resolve()
    assert config.data_dir == project.resolve() / "media"
    assert config.outputs_dir == config.data_dir / "outputs"
    assert config.inputs_dir == config.data_dir / "inputs"
    assert config.logs_dir == config.data_dir / "logs"
    assert config.reports_dir == config.data_dir / "reports"
    assert config.test_runs_dir == config.data_dir / "test-runs"
    assert config.workflows_dir == project.resolve() / "workflows"


def test_data_folder_defaults_to_data(tmp_path: Path) -> None:
    project = write_env(tmp_path / "gw", "")

    assert Config.load(project).data_dir == project.resolve() / "data"


def test_env_file_syntax(tmp_path: Path) -> None:
    project = write_env(
        tmp_path / "gw",
        "# a comment\n"
        "\n"
        "export COMFY_URL=http://127.0.0.1:8188  # trailing comment\n"
        'COMFY_ROOT="C:/Comfy UI/ComfyUI"\n'
        "COMFY_PYTHON='/opt/py # not a comment'\n"
        "# COMFY_LAUNCHER=commented-out\n",
    )

    config = Config.load(project)

    assert config.comfy_url == "http://127.0.0.1:8188"
    assert config.comfy_root == Path("C:/Comfy UI/ComfyUI")
    assert config.comfy_python == Path("/opt/py # not a comment")
    assert config.comfy_launcher is None


def test_process_environment_overrides_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = write_env(tmp_path / "gw", "COMFY_URL=http://from-file:8188\n")
    monkeypatch.setenv("COMFY_URL", "http://from-env:8188")

    assert Config.load(project).comfy_url == "http://from-env:8188"


def test_secrets_come_only_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = write_env(tmp_path / "gw", "HF_TOKEN=from-file\n")
    monkeypatch.setenv("HF_TOKEN", "from-shell")
    monkeypatch.setenv("CIVITAI_TOKEN", "from-shell")

    config = Config.load(project)

    assert config.secret("HF_TOKEN") == "from-file"
    assert config.secret("CIVITAI_TOKEN") is None


def test_empty_values_count_as_unset(tmp_path: Path) -> None:
    project = write_env(tmp_path / "gw", "COMFY_URL=\nHF_TOKEN=\n")

    config = Config.load(project)

    assert config.comfy_url is None
    assert config.secret("HF_TOKEN") is None


def test_base_urls_default_to_the_real_services(tmp_path: Path) -> None:
    config = Config.load(write_env(tmp_path / "gw", ""))

    assert config.hf_endpoint == "https://huggingface.co"
    assert config.github_url == "https://github.com"
    assert config.github_api_url == "https://api.github.com"
    assert config.manager_db_url == (
        "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main"
    )
    assert config.registry_url == "https://api.comfy.org"


def test_base_urls_can_be_overridden(tmp_path: Path) -> None:
    project = write_env(
        tmp_path / "gw",
        "HF_ENDPOINT=http://127.0.0.1:9000/hf/\n"
        "CG_GITHUB_URL=http://127.0.0.1:9000/github\n"
        "CG_GITHUB_API_URL=http://127.0.0.1:9000/github-api\n"
        "CG_MANAGER_DB_URL=http://127.0.0.1:9000/manager\n"
        "CG_REGISTRY_URL=http://127.0.0.1:9000/registry\n",
    )

    config = Config.load(project)

    assert config.hf_endpoint == "http://127.0.0.1:9000/hf"
    assert config.github_url == "http://127.0.0.1:9000/github"
    assert config.github_api_url == "http://127.0.0.1:9000/github-api"
    assert config.manager_db_url == "http://127.0.0.1:9000/manager"
    assert config.registry_url == "http://127.0.0.1:9000/registry"


def test_discovery_roots_can_be_overridden(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    project = write_env(tmp_path / "gw", "")
    (project / ".env").write_text(f"CG_DISCOVERY_ROOTS={a}{os.pathsep}{b}\n")

    assert Config.load(project).discovery_roots == (a, b)
    assert Config.load(write_env(tmp_path / "other", "")).discovery_roots is None


def test_comfy_ports_default_to_the_usual_ones_and_can_be_overridden(tmp_path: Path) -> None:
    assert Config.load(write_env(tmp_path / "a", "")).comfy_ports == (
        8188, 8000, 8189, 8190, 8001, 8288,
    )  # fmt: skip
    assert Config.load(write_env(tmp_path / "b", "CG_COMFY_PORTS=9000, 9001\n")).comfy_ports == (
        9000,
        9001,
    )


def test_mcp_tools_is_generic_unless_per_workflow(tmp_path: Path) -> None:
    assert Config.load(write_env(tmp_path / "a", "")).mcp_tools == "generic"
    per = write_env(tmp_path / "b", "MCP_TOOLS=per_workflow\n")
    assert Config.load(per).mcp_tools == "per_workflow"
    with pytest.raises(ConfigError, match="MCP_TOOLS"):
        Config.load(write_env(tmp_path / "c", "MCP_TOOLS=all\n"))


@pytest.mark.parametrize(
    ("url", "remote"),
    [
        (None, False),
        ("http://127.0.0.1:8188", False),
        ("http://localhost:8000", False),
        ("http://[::1]:8188", False),
        ("http://192.168.1.20:8188", True),
        ("https://comfy.example.com", True),
    ],
)
def test_a_comfyui_on_another_machine_is_remote(
    tmp_path: Path, url: str | None, remote: bool
) -> None:
    project = write_env(tmp_path / "gw", f"COMFY_URL={url}\n" if url else "")

    assert Config.load(project).comfy_is_remote is remote


def test_secrets_are_readable_by_code_but_never_shown(tmp_path: Path) -> None:
    project = write_env(
        tmp_path / "gw",
        "HF_TOKEN=hf_supersecret\nCIVITAI_TOKEN=civ_secret\nGATEWAY_API_KEY=gw_secret\n",
    )

    config = Config.load(project)

    assert config.secret("HF_TOKEN") == "hf_supersecret"
    assert config.secret("CIVITAI_TOKEN") == "civ_secret"
    assert config.secret("GATEWAY_API_KEY") == "gw_secret"
    for text in (repr(config), str(config)):
        for value in ("hf_supersecret", "civ_secret", "gw_secret"):
            assert value not in text


def test_only_known_secrets_can_be_read(tmp_path: Path) -> None:
    config = Config.load(write_env(tmp_path / "gw", "COMFY_URL=http://x\n"))

    with pytest.raises(KeyError):
        config.secret("COMFY_URL")


def test_project_folder_is_found_from_a_subfolder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = write_env(tmp_path / "gw", "COMFY_URL=http://found\n")
    (project / "workflows" / "flux").mkdir(parents=True)
    monkeypatch.chdir(project / "workflows" / "flux")

    assert Config.load().project_dir == project.resolve()


def test_project_folder_can_be_named_by_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = write_env(tmp_path / "gw", "")
    monkeypatch.setenv("CG_PROJECT_DIR", str(project))
    monkeypatch.chdir(tmp_path)

    assert Config.load().project_dir == project.resolve()


def test_outside_a_project_folder_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigError, match="cg init"):
        Config.load()
