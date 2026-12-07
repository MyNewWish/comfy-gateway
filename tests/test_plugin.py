"""The Claude Code plugin: manifests, and skills that use only real `cg` commands.

The skills are thin drivers of the CLI, so every `cg` command line they mention
must parse with the real CLI, every output code they branch on must be one the
code prints, and every exit code must be a documented `ExitCode`.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

import comfy_gateway
from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugin"
SKILLS = ("comfy-setup", "comfy-serve")
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SOURCE_TEXT = "\n".join(
    p.read_text(encoding="utf-8") for p in Path(comfy_gateway.__file__).parent.rglob("*.py")
)


def skill_text(name: str) -> str:
    return (PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8")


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


def test_the_marketplace_lists_the_plugin_folder() -> None:
    marketplace = load(REPO / ".claude-plugin" / "marketplace.json")
    plugin = load(PLUGIN / ".claude-plugin" / "plugin.json")

    assert KEBAB.match(marketplace["name"])
    assert marketplace["owner"]["name"]
    [entry] = marketplace["plugins"]
    assert entry["source"] == "./plugin"
    assert entry["name"] == plugin["name"]
    assert KEBAB.match(plugin["name"])
    assert not plugin["name"].startswith(("claude-", "anthropic-"))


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
