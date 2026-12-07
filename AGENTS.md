# comfy-gateway

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on `MyNewWish/comfy-gateway` (via the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Development commands

Python package managed with `uv` (see `docs/development.md`). Before finishing a change, run:

- `uv run ruff check` and `uv run ruff format --check`: lint and formatting
- `uv run pyright`: type checking (strict for `src/comfy_gateway`)
- `uv run pytest`: tests; `gpu`-marked tests are opt-in with `-m gpu`
