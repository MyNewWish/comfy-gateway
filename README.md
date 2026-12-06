# comfy-gateway

[![CI](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml)

Set up local ComfyUI workflows and serve them as an OpenAI-compatible API and MCP server. See the spec in [issue #1](https://github.com/MyNewWish/comfy-gateway/issues/1), the [glossary](GLOSSARY.md) and the [decision records](docs/adr/).

## Claude Code plugin

This repo is also a Claude Code plugin marketplace. The `comfy-gateway` plugin (in `plugin/`) has two skills that drive the `cg` CLI: `comfy-setup` (init, doctor, setup, Approvals, restart, Test runs, Mapping edits) and `comfy-serve` (serve, stdio MCP, client configuration).

```
/plugin marketplace add MyNewWish/comfy-gateway
/plugin install comfy-gateway@comfy-gateway
```

`cg serve --print-config` prints the client configuration snippets (Claude Code, Cursor, Claude Desktop, OpenAI SDK) without starting anything.

## Development

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs a suitable Python (3.10+).

```sh
uv sync                     # create .venv and install dev tools
uv run cg --version         # the CLI

uv run ruff check           # lint
uv run ruff format          # format (use --check to verify only)
uv run pyright              # type check
uv run pytest               # tests (gpu-marked tests are skipped)
uv run pytest -m gpu        # opt-in: tests against a real ComfyUI and GPU
```

Optional: `uv run pre-commit install` runs ruff and pyright on every commit.

### CLI output contract

Every `cg` command prints one line per item: an upper-case code, a subject and optional `key=value` fields (values with spaces are JSON-quoted), e.g. `CREATED .env` or `MISSING_UV uv install="..."`. Field names are shared: `detail=` is prose for a human, `reason=` a short keyword to branch on (e.g. `reason=torch-family`), `fix=` a command or step that resolves the item, `note=` background; a command run outside a Project folder prints `NO_PROJECT - detail=` (exit 1). Sizes in `*_gb=` fields and prompts are GiB (1024³ bytes). With `--json`, a final line holds `{"command", "ok", "exit_code", "items"}`. Exit codes (`comfy_gateway.output.ExitCode`): 0 ok, 1 error, 2 usage, 3 missing uv, 4 missing secret, 5 needs approval, 6 validation failed, 7 ComfyUI down, 8 Test run failed, 9 needs confirmation, 10 ComfyUI busy.

### Test fakes

`tests/fakes/` holds the fakes every slice tests against, loaded as pytest fixtures (`fake_comfy`, `fake_comfy_launcher`, `fake_internet`, `fake_nvidia_smi`, `project_dir`). `project_dir` sets `CG_COMFY_PORTS` and `CG_DISCOVERY_ROOTS` so no test reaches a real ComfyUI; `tests/fakes/installs.py` lays out portable, Desktop-app and venv installs under a discovery root. The fake ComfyUI replays responses in `tests/fakes/recorded/`; refresh them from a real ComfyUI with `uv run python tests/fakes/record_comfy.py http://127.0.0.1:8188`.
