"""The repo as a published skill package: manifests, and skills that use only real `cg` commands.

Every installer (Claude Code, Codex and Copilot through `.claude-plugin/`, skills.sh
and Gemini through `skills/`) reads the same files. The skills are thin drivers of
the CLI, so every `cg` command line they mention must parse with the real CLI,
every output code they branch on must be one the code prints, and every exit code
must be a documented `ExitCode`.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

import comfy_gateway
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pyright: ignore[reportMissingImports]

REPO = Path(__file__).resolve().parents[1]
MANIFESTS = REPO / ".claude-plugin"
SKILLS_DIR = REPO / "skills"
SKILLS = ("comfy-setup", "comfy-serve")
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
HARNESS_SPECIFIC = re.compile(
    r"AskUserQuestion|TodoWrite|\bSkill tool\b|/plugin\b|\.claude/|CLAUDE\.md|\bplugin\b"
    r"|slash command",
    flags=re.I,
)
"""Concepts that hold in one agent CLI only; the skills run in any of them."""
MCP_CLIENT_NAMES = re.compile(
    r"claude-code|claude-desktop|claude_desktop_config\.json|claude mcp add"
    r"|Claude (?:Code|Desktop)|[\\/]Claude[\\/]"
)
"""Clients `cg serve --print-config` prints snippets for, which comfy-serve names."""
SOURCE_TEXT = "\n".join(
    p.read_text(encoding="utf-8") for p in Path(comfy_gateway.__file__).parent.rglob("*.py")
)


def skill_text(name: str) -> str:
    return (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")


def code_spans(text: str) -> list[str]:
    """Inline code and fenced code block lines."""
    spans = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)
    lines = [line for block in spans for line in block.splitlines()]
    inline = re.findall(r"(?<!`)`([^`\n]+)`(?!`)", re.sub(r"```.*?```", "", text, flags=re.S))
    return lines + inline


def cg_commands(text: str) -> list[list[str]]:
    commands: list[list[str]] = []
    for span in code_spans(text):
        match = re.search(r"(?:^|\s)cg\s+(.+)$", span.strip())
        if match:
            commands.append(shlex.split(match.group(1), posix=True))
    return commands


def frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "frontmatter must start on line 1"
    block = text.split("---\n", 2)[1]
    return dict(
        (key.strip(), value.strip())
        for key, _, value in (line.partition(":") for line in block.splitlines() if line)
    )


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_marketplace_lists_the_plugin_at_the_repo_root() -> None:
    marketplace = load(MANIFESTS / "marketplace.json")
    plugin = load(MANIFESTS / "plugin.json")

    assert KEBAB.match(marketplace["name"])
    assert marketplace["owner"]["name"]
    [entry] = marketplace["plugins"]
    assert entry["source"] == "./"
    assert entry["name"] == plugin["name"]
    assert KEBAB.match(plugin["name"])
    assert not plugin["name"].startswith(("claude-", "anthropic-"))


def test_the_plugin_lists_exactly_the_skill_folders() -> None:
    plugin = load(MANIFESTS / "plugin.json")
    folders = {path.parent.name for path in SKILLS_DIR.glob("*/SKILL.md")}

    assert folders == set(SKILLS)
    assert all(path.startswith("./") for path in plugin["skills"])
    assert sorted(plugin["skills"]) == sorted(f"./skills/{name}" for name in folders)


def test_the_plugin_version_is_the_package_version() -> None:
    plugin = load(MANIFESTS / "plugin.json")
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))

    assert plugin["version"] == pyproject["project"]["version"]


def test_the_readme_links_every_shipped_skill() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    links = set(re.findall(r"\]\(([^)\s]+)\)", readme))
    shipped = {path.relative_to(REPO).as_posix() for path in SKILLS_DIR.glob("*/SKILL.md")}

    assert shipped
    assert shipped - links == set()


def test_the_skills_folder_holds_no_symlinks() -> None:
    assert not [path for path in SKILLS_DIR.rglob("*") if path.is_symlink()]


@pytest.mark.parametrize("name", SKILLS)
def test_each_skill_is_short_and_named_after_its_folder(name: str) -> None:
    text = skill_text(name)
    meta = frontmatter(text)

    assert meta["name"] == name
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) <= 150


@pytest.mark.parametrize("name", SKILLS)
def test_every_cg_command_a_skill_mentions_parses(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    commands = cg_commands(skill_text(name))
    assert commands

    for argv in commands:
        try:
            main([*argv, "--help"])
        except SystemExit as exit_:
            assert exit_.code == 0, f"cg {shlex.join(argv)}: {capsys.readouterr().err}"
        else:
            pytest.fail(f"cg {shlex.join(argv)} did not reach --help")


@pytest.mark.parametrize("name", SKILLS)
def test_every_output_code_and_exit_code_a_skill_branches_on_exists(name: str) -> None:
    text = skill_text(name)
    codes = {
        word
        for span in code_spans(text)
        for word in re.findall(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\b[A-Z]{3,}\b", span)
    }
    codes.discard("CODE")  # the line format, `CODE subject key=value ...`
    assert codes
    for code in codes:
        assert f'"{code}"' in SOURCE_TEXT or f"{code}=" in SOURCE_TEXT, code

    exits = {int(n) for n in re.findall(r"\bexit (\d+)", text)}
    assert exits
    assert exits <= {int(code) for code in ExitCode}


def test_the_setup_skill_approves_only_after_the_users_yes() -> None:
    text = skill_text("comfy-setup")
    approval = text[text.index("## Approval") :]
    approval = approval[: approval.find("\n## ", 1)]

    assert "cg approve" in approval
    assert re.search(r"explicit\s+yes", approval)
    assert approval.index("explicit") < approval.index("cg approve")
    assert "--yes" not in approval.replace("never approves", "")


def test_the_serve_skill_gets_client_snippets_from_the_cli() -> None:
    commands = cg_commands(skill_text("comfy-serve"))

    assert any(argv[:1] == ["serve"] and "--print-config" in argv for argv in commands)
    assert any(argv[:2] == ["mcp", "--stdio"] for argv in commands)


def test_the_setup_skill_gives_a_next_step_for_each_install_outcome() -> None:
    text = skill_text("comfy-setup")
    commands = cg_commands(text)
    summary = text[text.index("`FAILED <id>") :].split("\n", 1)[0]
    recreate = text[text.index("## Recreate on another machine") :]

    assert any(argv[0] == "test" and "--timeout" in argv for argv in commands)
    assert re.search(r"exit 9\b", summary) and re.search(r"exit 4\b", summary)
    assert "`STILL_MISSING" in text
    assert recreate.index("`cg models`") < recreate.index("--from-manifest")
    assert "cg models --verify" in recreate


def test_the_serve_skill_names_both_transports_and_when_to_pick_each() -> None:
    text = skill_text("comfy-serve")
    connect = text[text.index("## 3. Connect clients") :]
    connect = connect[: connect.find("\n## ", 1)]

    assert "`transport=http`" in connect
    assert "`transport=stdio`" in connect
    assert re.search(r"[Pp]ick\s+`?stdio`?", connect)


@pytest.mark.parametrize("name", SKILLS)
def test_no_skill_relies_on_one_agent_cli(name: str) -> None:
    text = skill_text(name)

    assert not HARNESS_SPECIFIC.findall(text)
    assert not re.findall(r".{0,30}claude.{0,30}", MCP_CLIENT_NAMES.sub("", text), flags=re.I)


def test_the_serve_skill_offers_every_client_print_config_prints() -> None:
    printed = set(re.findall(r'"CONFIG",\s*"([a-z-]+)"', SOURCE_TEXT))
    table = {
        row.split("|")[1].strip().strip("`")
        for row in re.findall(r"^\|.*", skill_text("comfy-serve"), flags=re.M)
    }

    assert {"claude-code", "codex", "cursor", "claude-desktop", "openai-sdk"} <= printed
    assert printed <= table
