# 8. The plugin manifest carries no version

Status: accepted (2026-12-07); supersedes the version rule in ADR 0007

## Context
ADR 0007 made the plugin `version` equal the package version and had releases bump both, but nothing did it for us: a manual bump of `.claude-plugin/plugin.json` alone broke `main`. The plugin version is not cosmetic. Claude Code documents that setting `version` "pins the plugin to that version until you change it", so users keep their cached copy however many commits land, and a forgotten bump leaves them on stale skills. The package version does little today: installs come from git, each Project pins comfy-gateway to a commit, and the skills check `skill_api`, not the version.

## Decision
Neither `.claude-plugin/plugin.json` nor its entry in `.claude-plugin/marketplace.json` has a `version`. Without one, Claude Code uses the commit SHA; Copilot CLI documents `version` as optional; Codex falls back to the version directory `local` (`DEFAULT_PLUGIN_VERSION` in codex-rs). Plugin users track commits on `main`. `pyproject.toml` (with `uv.lock`, kept in step by `uv version`) is the only version, and still feeds `cg --version` and `cg version`.

## Consequences
A skill change needs no version bump, and there is one version string that cannot disagree with another copy. A test fails if a `version` comes back in either manifest. Every merge to `main` ships to plugin users, so `main` must stay releasable (a PR and green CI before merging). Whether `codex plugin marketplace upgrade` refreshes an unversioned plugin is unverified.
