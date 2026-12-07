---
name: comfy-serve
description: Serve comfy-gateway Workflows to clients with its `cg` CLI. Use to start, check or restart the OpenAI-compatible API and MCP server; connect Claude Code, Codex, Cursor, Claude Desktop or an OpenAI SDK script (configuration snippets, MCP over HTTP or stdio); expose the server on the network or behind an API key; give each Workflow its own MCP tool; or free disk space with `cg gc`.
---

# comfy-serve

You drive serving through `cg` commands only. Each command prints one item per line, `CODE subject key=value ...`, and ends with an exit code. Branch on the exit code first, then read the items it names. `.env` stays unread: never read, print or search it, because it holds secrets. Settings and keys reach it through the user's own editor. Some agent CLIs also block reading it; that is extra protection, and the rule holds without it.

Run every `cg` command from the Project folder, prefixed with `uv run`. No Project folder or no Workflow yet: use the comfy-setup skill first.

## 0. Check the gateway version

Every conversation, before any other `cg` command, run `cg version`. A Project pins comfy-gateway to the commit that created it, and this skill needs `skill_api=1` or higher. When the `VERSION` line shows less, or the command fails (older `cg` has no `version` command), update without asking: from the Project folder run `uvx --refresh --from git+https://github.com/MyNewWish/comfy-gateway cg update`, tell the user the old and new pin from its `UPDATED` line (Workflows and `.env` are kept), and run `cg version` again. `UPDATE_FAILED`: relay `detail=`; a running `cg serve` can lock the Project's files on Windows, so after the user agrees, stop the server you started in the background (or the user stops theirs), then retry once. `VENDORED`: relay `detail=`.

## 1. Check what will be served

`cg validate` checks every Workflow against the running ComfyUI.

- exit 0: one `OK <id>` per Workflow; each becomes one model in `/v1/models` and one MCP Workflow.
- exit 6: `INVALID <id>` Workflows are skipped by the server while the rest serve. Offer the comfy-setup skill to fix them.
- exit 7: ComfyUI is down. `cg serve` starts a local ComfyUI itself unless `.env` has `COMFY_AUTOSTART=false`; carry on.

## 2. Start the server

`cg serve` serves every valid Workflow as an OpenAI-compatible API under `/v1` and as an MCP server (streamable HTTP) under `/mcp`, at `CG_HOST:CG_PORT` (default `127.0.0.1:8100`). It runs until stopped, so start it as a background process, or let the user run `serve.bat` / `serve.sh` from the Project folder.

- `SERVING <url> auth=on|off`: up. The server answers 503 until ComfyUI is reachable.
- `UI <url>/ui`: a test page in the browser to try each served Workflow (a form from its Params, sample inputs pre-filled, the result shown inline). Give the user this URL. With `auth=on` the page asks for the key once.
- exit 4 `REFUSED <host>`: a non-local bind needs a key. The user either adds `GATEWAY_API_KEY=<key>` to `.env` in their editor, or binds locally with `cg serve --host 127.0.0.1`.
- exit 7 `COMFY_DOWN`: no ComfyUI location is saved; run the comfy-setup skill's `cg doctor` step.
- exit 1 `NO_PROJECT`: run from the Project folder, or pass `--project <dir>`.

Other address: `cg serve --host <host> --port 8200`. Logs: the Data folder's `logs/gateway.log`, plus `job.log` in each Job folder.

Confirm it is up by asking `GET <url>/v1/models` (for example `curl http://127.0.0.1:8100/v1/models`): one model per served Workflow, and `"untested": true` marks Workflows whose Test run has not passed; tell the user which. A 503 means ComfyUI is still starting; ask again shortly. With `auth=on` the route needs the key, which you never hold: a 401 already proves the server answers, and the user can repeat the request with their key.

**Stop and restart**: `.env` and Mapping changes take effect only when the server starts again. If you started `cg serve` in the background, stop that process before running `cg serve` again; otherwise the old server keeps the port and the old settings. If the user runs it, ask them to stop and restart it.

## 3. Connect clients

`cg serve --print-config` prints one `CONFIG <client> transport=http|stdio` item per snippet, for the same address (`--host`, `--port` as for serving). Add `--json` for a final JSON line with every snippet unquoted.

| client | fields | what the user does |
| --- | --- | --- |
| `claude-code` | `command=` | Runs the `claude mcp add` command. |
| `codex` | stdio `command=`; http `file=` `toml=` | Runs the `codex mcp add` command, or adds the `toml=` table to `~/.codex/config.toml`. |
| `cursor` | `file=` `json=` | Merges `json=` into `.cursor/mcp.json`. |
| `claude-desktop` | `file=` `json=` | Merges `json=` into `claude_desktop_config.json`. |
| `openai-sdk` | `base_url=` `python=` | Uses `python=` as the client constructor. |

Show the snippet for the user's client. `claude mcp add`, `codex mcp add` and config file edits change the client's persistent configuration: run or write them only after the user says yes.

- `transport=http` needs `cg serve` running. With `auth=on`, the snippet refers to the key as the environment variable `GATEWAY_API_KEY`; the user sets it in the client's environment from their `.env` (relay `note=`). The key itself stays out of chat.
- `transport=stdio` makes the client start `cg mcp --stdio` itself; nothing else needs to run. Result URLs in stdio replies work only while `cg serve` runs too; result paths always work.

`claude-code`, `codex` and `cursor` get both snippets: pick `stdio` unless the user will keep `cg serve` running anyway or the client runs on another machine (then `http`, with the server's reachable address as `--host`). `claude-desktop` and `openai-sdk` get one snippet each.

Claude Desktop: `claude_desktop_config.json` lives in %APPDATA%\Claude\ on Windows and ~/Library/Application Support/Claude/ on macOS; the user restarts Claude Desktop after editing it. The snippet's `command` is `uv`, and a client started from the desktop often lacks the shell's PATH, so the server fails to start. The fix: the absolute path to `uv` as `command` (the output of `where uv` on Windows, `which uv` on macOS).

## 4. What clients see

- MCP: generic tools `list_workflows`, `describe_workflow` (Param schema and `prompt_guide`), `run_workflow` (waits up to `wait_s`, else returns a job id), `get_job`, `cancel_job`; each `prompt_guide` is also an MCP prompt. With few Workflows, `MCP_TOOLS=per_workflow` in `.env` gives one typed tool per Workflow instead.
- OpenAI API: `/v1/models`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/videos`, and `/v1/chat/completions` for text-output Workflows. Workflow Params go as extra body fields.

`.env` changes such as `MCP_TOOLS` need a restart (see **Stop and restart** in step 2).

## Disk

Old reference inputs pile up in the Data folder and ComfyUI's input folder. `cg gc --older-than 30d --dry-run` lists what would go; after the user agrees, run it again without `--dry-run`.
