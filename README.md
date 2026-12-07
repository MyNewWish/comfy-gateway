# comfy-gateway

[![CI](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml)

Set up local ComfyUI workflows and serve them as an OpenAI-compatible API and MCP server. See the spec in [issue #1](https://github.com/MyNewWish/comfy-gateway/issues/1), the [glossary](GLOSSARY.md) and the [decision records](docs/adr/).

## Agent skills

Two agent skills drive the `cg` CLI and work in any coding agent that can run shell commands: `comfy-setup` (init, doctor, setup, Approvals, restart, Test runs, Mapping edits) and `comfy-serve` (serve, stdio MCP, client configuration). They live in [`skills/`](skills/), one folder per skill in the Agent Skills layout, and the root [`.claude-plugin/`](.claude-plugin/) manifest lists them for the agents that install plugins.

Pick one route per agent: installing through two routes gives you each skill twice. Plugin routes update themselves; the Gemini CLI and skills.sh routes need a re-run.

<details>
<summary><strong>Claude Code</strong></summary>

```
/plugin marketplace add MyNewWish/comfy-gateway
/plugin install comfy-gateway@comfy-gateway
```

Or from a shell: `claude plugin marketplace add MyNewWish/comfy-gateway`, then `claude plugin install comfy-gateway@comfy-gateway`. Updates with the marketplace.

</details>

<details>
<summary><strong>Codex</strong></summary>

```
codex plugin marketplace add MyNewWish/comfy-gateway
codex plugin add comfy-gateway@comfy-gateway
```

Updates itself at startup.

</details>

<details>
<summary><strong>GitHub Copilot</strong> (CLI and VS Code)</summary>

```
copilot plugin marketplace add MyNewWish/comfy-gateway
copilot plugin install comfy-gateway@comfy-gateway
```

To update automatically, add the marketplace once to `~/.copilot/settings.json`:

```json
{
  "extraKnownMarketplaces": {
    "comfy-gateway": {
      "source": { "source": "github", "repo": "MyNewWish/comfy-gateway" },
      "autoUpdate": true
    }
  }
}
```

VS Code: run **Chat: Install Plugin From Source** and enter `https://github.com/MyNewWish/comfy-gateway`.

</details>

<details>
<summary><strong>Gemini CLI</strong> (manual updates)</summary>

```
gemini skills install https://github.com/MyNewWish/comfy-gateway.git --path skills
```

Re-run the command to update.

</details>

<details>
<summary><strong>Any other agent, or editable files</strong> (manual updates)</summary>

```
npx skills@latest add MyNewWish/comfy-gateway -a <agent>  # pi, cursor, opencode, windsurf, amp, ...; omit -a to choose
```

[skills.sh](https://skills.sh) copies editable skill files into your project. Run `npx skills@latest update` to update.

</details>

The skills never read `.env`, which holds your secrets; you add keys and settings to it in your own editor. `cg init` also writes Claude Code deny rules for `.env` into the Project folder's `.claude/settings.json`; other agents rely on the skills' rule.

`cg serve --print-config` prints the client configuration snippets (Claude Code, Codex, Cursor, Claude Desktop, OpenAI SDK) without starting anything.

## Setting up Workflows

Setup starts from what you want to make, a Task: `text2image`, `image2image`, `text2video`, `image2video`, `text2audio` or `reference2audio`. The `comfy-setup` skill walks through it as one conversation; every step is also a plain `cg` command, run from the Project folder:

1. **Compare.** `cg templates --task text2video` lists the Predefined Templates for that Task (label `fast` / `balanced` / `best_quality`, "pick this if…", installed or partly downloaded, download size, VRAM need and fit for your GPU, required tokens and licences, and the measured time of the Task's reference job on this machine or `not_measured`), then your own Custom Workflows (with the same state, size, VRAM and requirement fields, from their Manifests) and a bring-your-own entry. Rows too big for your GPU are hidden; `--all` shows them. ComfyUI may be down.
2. **Choose.** Pick one or more rows (`template:<name>`), your own workflow files or URLs, or both, and a Test level: `skip`, `quick`, `standard` or `full` (default: `standard` for Predefined Templates, `quick` for the rest).
3. **Check.** `cg setup template:z-image-turbo my-workflow.json --check` lists every blocker of every pick at once (missing tokens with the licence page, Node pack and pickle model Approvals with their Trust reports, models to download or choose, disk space for all downloads together) and ends with `BLOCKED` or `CLEAR` per pick. Nothing is downloaded, installed or written.
4. **Install.** The same command without `--check`, plus `--test <level>`, `--yes` to download the planned models (it never approves anything) and `--model <file>=<url>` for models you chose. Picks install one after another; a pick still blocked is dropped and a failure does not stop the rest. Approvals are always your own explicit decision: `cg approve <pack>@<commit>` or `cg approve <file>@<sha256>`, per target.
5. **Restart.** `cg setup` never restarts ComfyUI on its own, because a restart kills queued prompts. When Node packs were installed it prints `RESTART_NEEDED` with the command to continue; add `--restart` for one restart after all installs (`--force` even while prompts are queued). If `cg` cannot restart this ComfyUI (`method=manual`: remote, or no ComfyUI-Manager and no `COMFY_LAUNCHER`; shown with or without `--restart`), restart it yourself and run that command.
6. **Summary.** One line per pick: `READY`, `INSTALLED_UNTESTED` (served, marked untested; `cg test <id> --level quick` later), `RESTART_PENDING`, `FAILED reason=` or `DROPPED blockers=`. The exit code is 0 only when nothing failed or was dropped.

Models download with the built-in downloader: large files come as 16 MB ranged pieces over `CG_DOWNLOAD_WORKERS` connections (default 16), resume after a break, and land only once their SHA-256 matches. To use Hugging Face's own downloader (`huggingface_hub`, with Xet) for files on Hugging Face, install the extra (`uv sync --extra hf`, or `comfy-gateway[hf]`) and pass `--downloader hf` or set `CG_DOWNLOADER=hf` in `.env` or the environment; the flag wins over the environment, which wins over `.env`. Files on other hosts always use the built-in downloader, and pickle files still go through quarantine and Approval.

`cg setup --from-manifest` recreates the Workflows of a Project on another machine from their Manifests.

## Test page

`cg serve` also serves a test page at `/ui` (it prints `UI http://127.0.0.1:8100/ui` after `SERVING`). Pick a served Workflow and the page builds a form from its Params (defaults, limits, enums), with the bundled Fixtures pre-filled for required image, mask and audio inputs. Run sends one Job through the same OpenAI route a client would use for the Workflow's outputs (images, videos, speech or chat completions) and shows the outputs inline with the seed used and the time taken. With `GATEWAY_API_KEY` set, the page asks for the key once and keeps it for the browser tab only.

The page reads `GET /v1/models/{model}`, which adds the Workflow's Params (as JSON schema; media Params carry `x-param-type`), `outputs` and `prompt_guide` to the OpenAI model object. Image, video and chat responses also carry the resolved `seed`, and speech an `X-Seed` header.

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

### Skill test cases (behavioural evals)

Each skill has test cases under `skills/<skill>/evals/<case>/` in the layout `claude plugin eval` reads: `prompt.md` (run settings, then the user's prompt), `case.yaml` (expected outcome, scaffold script) and `graders/` (one checked behaviour per file). A case's `scaffold.sh` runs `tests/fakes/scaffold.sh <case>`, which turns the run's folder into a Project folder whose `.env` points at the fakes above, started outside pytest by `tests/fakes/scaffold.py start <case>` (each case's scenario has the case's name); they stop when the run's folder is deleted. Nothing reaches your real ComfyUI or the internet. Run them from a skill folder (needs this checkout's `.venv`, so `uv sync` first):

```sh
cd skills/comfy-setup
claude plugin eval . --allow-tools Bash --scaffold --runs 1    # add --case <name> for one case
```

On Windows the harness runs scaffold scripts with the first `bash` on PATH; put Git Bash first (`$env:PATH = "C:\Program Files\Git\bin;$env:PATH"`), since WSL's `bash.exe` cannot read Windows paths. The `Bash` grant also needs a sandbox for the agent's shell: where the session has none (`sandbox required but unavailable`, e.g. Windows while its sandbox is not active), the harness refuses to start the agent but still grades the empty run, so a case can score above 0 without the agent doing anything. Read the run's notes before its score; run the cases on Linux or macOS when this happens.

Each case runs with and without the skill. These are real, billed model runs on your Claude account, so they are opt-in and not part of `uv run pytest` (which only tests the scaffold, in `tests/test_eval_scaffold.py`). Results go to `evals/results/` (git-ignored).
