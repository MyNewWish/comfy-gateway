# Development

Everything you need to work on comfy-gateway itself: the toolchain, the checks to run, the CLI output contract and the test fakes.

## Setup and checks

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

## Versions

The plugin manifest carries no version (ADR 0008), so plugin users update to every commit merged to `main`; keep `main` releasable. The package version lives only in `pyproject.toml`. Bump it with `uv version --bump patch`, which updates `pyproject.toml` and `uv.lock` together.

## CLI output contract

Every `cg` command prints one line per item: an upper-case code, a subject and optional `key=value` fields (values with spaces are JSON-quoted), e.g. `CREATED .env` or `MISSING_UV uv install="..."`. Field names are shared: `detail=` is prose for a human, `reason=` a short keyword to branch on (e.g. `reason=torch-family`), `fix=` a command or step that resolves the item, `note=` background; a command run outside a Project folder prints `NO_PROJECT - detail=` (exit 1). Sizes in `*_gb=` fields and prompts are GiB (1024³ bytes). With `--json`, a final line holds `{"command", "ok", "exit_code", "items"}`. Exit codes (`comfy_gateway.output.ExitCode`): 0 ok, 1 error, 2 usage, 3 missing uv, 4 missing secret, 5 needs approval, 6 validation failed, 7 ComfyUI down, 8 Test run failed, 9 needs confirmation, 10 ComfyUI busy.

## Test fakes

`tests/fakes/` holds the fakes every slice tests against, loaded as pytest fixtures (`fake_comfy`, `fake_comfy_launcher`, `fake_internet`, `fake_nvidia_smi`, `project_dir`). `project_dir` sets `CG_COMFY_PORTS` and `CG_DISCOVERY_ROOTS` so no test reaches a real ComfyUI; `tests/fakes/installs.py` lays out portable, Desktop-app and venv installs under a discovery root. The fake ComfyUI replays responses in `tests/fakes/recorded/`; refresh them from a real ComfyUI with `uv run python tests/fakes/record_comfy.py http://127.0.0.1:8188`.

## Skill test cases (behavioural evals)

Each skill has test cases under `skills/<skill>/evals/<case>/` in the layout `claude plugin eval` reads: `prompt.md` (run settings, then the user's prompt), `case.yaml` (expected outcome, scaffold script) and `graders/` (one checked behaviour per file). A case's `scaffold.sh` runs `tests/fakes/scaffold.sh <case>`, which turns the run's folder into a Project folder whose `.env` points at the fakes above, started outside pytest by `tests/fakes/scaffold.py start <case>` (each case's scenario has the case's name); they stop when the run's folder is deleted. Nothing reaches your real ComfyUI or the internet. Run them from a skill folder (needs this checkout's `.venv`, so `uv sync` first):

```sh
cd skills/comfy-setup
claude plugin eval . --allow-tools Bash --scaffold --runs 1    # add --case <name> for one case
```

On Windows the harness runs scaffold scripts with the first `bash` on PATH; put Git Bash first (`$env:PATH = "C:\Program Files\Git\bin;$env:PATH"`), since WSL's `bash.exe` cannot read Windows paths. The `Bash` grant also needs a sandbox for the agent's shell: where the session has none (`sandbox required but unavailable`, e.g. Windows while its sandbox is not active), the harness refuses to start the agent but still grades the empty run, so a case can score above 0 without the agent doing anything. Read the run's notes before its score; run the cases on Linux or macOS when this happens.

Each case runs with and without the skill. These are real, billed model runs on your Claude account, so they are opt-in and not part of `uv run pytest` (which only tests the scaffold, in `tests/test_eval_scaffold.py`). Results go to `evals/results/` (git-ignored).
