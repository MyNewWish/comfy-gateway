# comfy-gateway

Set up local ComfyUI workflows and serve them as an OpenAI-compatible API and MCP server. See the spec in [issue #1](https://github.com/MyNewWish/comfy-gateway/issues/1), the [glossary](GLOSSARY.md) and the [decision records](docs/adr/).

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
