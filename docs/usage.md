# Setting up and trying Workflows

What the skills do for you, step by step, and the test page `cg serve` adds.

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
