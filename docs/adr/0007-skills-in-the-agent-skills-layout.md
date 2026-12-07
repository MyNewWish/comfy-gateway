# 7. Skills ship in the Agent Skills layout at the repo root

Status: accepted (2026-12-07); the version rule is superseded by ADR 0008

## Context
The comfy-setup and comfy-serve skills only drive the `cg` CLI, so any agent CLI that runs shell commands can use them. They sat in a nested `plugin/` folder that only Claude Code's marketplace pointed at, and their text assumed Claude Code. ADR 0002 already limits this repo to the package and its skills; this decides where the skills sit and who can install them.

## Decision
Each skill lives at `skills/<skill-name>/SKILL.md`, in the Agent Skills standard layout. One plugin manifest, `.claude-plugin/plugin.json` at the repo root, lists every skill folder in its `skills` array, and the root marketplace entry points at `./`. Claude Code, Codex and Copilot read this manifest (Codex falls back to `.claude-plugin/` when there is no `.codex-plugin/`); Gemini CLI installs from `skills/`, and skills.sh covers the other agents. There is no second manifest, no generated copy and no symlink. ~~The plugin `version` equals the package version.~~ (Superseded by ADR 0008: the plugin manifest carries no version.) Skill text names no feature of a single agent CLI: a protection one CLI adds, such as Claude Code's deny rule for `.env` that `cg init` still writes, is described as optional, and the agent follows the rule itself.

## Consequences
One copy of the skills installs into many agent CLIs, and the install ids stay `comfy-gateway@comfy-gateway`. ~~Releases bump the package and plugin versions together.~~ (Superseded by ADR 0008.) Tests guard the manifest's `skills` array, the absence of symlinks and the harness-neutral wording. The old `source: ./plugin` path is gone, so managed installs pick up the new layout on their next update.
