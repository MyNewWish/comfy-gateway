# comfy-gateway

> [!WARNING]
> **comfy-gateway is deprecated. Use [ComfyUI-Workflow-Endpoints](https://github.com/MyNewWish/ComfyUI-Workflow-Endpoints) instead.**
>
> comfy-gateway lets an AI agent drive the setup, so if it is misused, the agent may install packages you don't want. ComfyUI-Workflow-Endpoints is a new project that covers similar ground: installing templates and their models, and calling them through an API and an MCP server. It is a ComfyUI custom node that adds no Python package dependencies.

[![CI](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MyNewWish/comfy-gateway/actions/workflows/ci.yml)

> [!NOTE]
> comfy-gateway has only been tested on Windows, with Claude Code as the agent, against a local ComfyUI on an NVIDIA RTX 4080. Other operating systems, agent CLIs and GPUs should work but are untested. If something goes wrong, please [open a GitHub issue](https://github.com/MyNewWish/comfy-gateway/issues).

Your local ComfyUI, callable from any agent or script.

[![Watch the 1:42 intro video on YouTube](docs/media/intro-thumbnail.png)](https://youtu.be/TckCDiyJIS4)

comfy-gateway turns ComfyUI workflows into Workflows with a clean interface, then serves them as an OpenAI-compatible API and an MCP server. Ask your coding agent for a text-to-video Workflow and it compares the Templates that fit your GPU, downloads the models, asks before installing anything that can run code, and checks the result with a Test run. Then generate images, video and audio from Claude Code, Claude Desktop, Codex, Cursor or an OpenAI SDK script.

## Installation

**Deprecated:** for new setups, install [ComfyUI-Workflow-Endpoints](https://github.com/MyNewWish/ComfyUI-Workflow-Endpoints#install) instead. The steps below are kept for existing users.

In Claude Code:

```
/plugin marketplace add MyNewWish/comfy-gateway
/plugin install comfy-gateway@comfy-gateway
```

Or from a shell: `claude plugin marketplace add MyNewWish/comfy-gateway`, then `claude plugin install comfy-gateway@comfy-gateway`. Updates with the marketplace.

Then ask Claude to set up a Workflow ("set up a fast text-to-image workflow"). The `comfy-setup` skill takes it from there: it creates a Project folder, finds or installs ComfyUI, and walks you through picking a Template.

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and an NVIDIA GPU or a ComfyUI you already run.

<details>
<summary><strong>Codex, GitHub Copilot, Gemini CLI and other agents</strong></summary>

Pick one route per agent: installing through two routes gives you each skill twice.

Codex (updates itself at startup):

```
codex plugin marketplace add MyNewWish/comfy-gateway
codex plugin add comfy-gateway@comfy-gateway
```

GitHub Copilot CLI:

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

GitHub Copilot in VS Code: run **Chat: Install Plugin From Source** and enter `https://github.com/MyNewWish/comfy-gateway`.

Gemini CLI (re-run to update):

```
gemini skills install https://github.com/MyNewWish/comfy-gateway.git --path skills
```

Any other agent, with editable skill files from [skills.sh](https://skills.sh) (`npx skills@latest update` to update):

```
npx skills@latest add MyNewWish/comfy-gateway -a <agent>  # pi, cursor, opencode, windsurf, amp, ...; omit -a to choose
```

</details>

The skills only drive the `cg` CLI, and you can run it yourself without any agent. Start a Project folder straight from the repo, no clone needed:

```
uvx --from git+https://github.com/MyNewWish/comfy-gateway cg init my-project
```

`cg serve --print-config` prints the configuration for each client (Claude Code, Claude Desktop, Codex, Cursor, OpenAI SDK). The [usage guide](docs/usage.md) has every setup step as a plain `cg` command.

## Why comfy-gateway

### 1. You don't know which model to pick, or what it needs

ComfyUI workflows name models and custom nodes but rarely say where to get them, how big they are, or whether they fit your GPU.

**The fix:** Predefined Templates for each Task (`text2image`, `image2video`, `text2audio`, ...), labelled `fast`, `balanced` or `best_quality`, with download size, VRAM need and the time a reference job took on your machine. Rows too big for your GPU are hidden. `cg setup` downloads every model with its SHA-256 checked, and your own workflow files work too.

### 2. You can't tell if a custom node is safe

A Node pack is code from a stranger's repository, and some models are pickle files that can run code when loaded.

**The fix:** before anything that can run code is installed, comfy-gateway gathers a Trust report (provenance, static scan, verdict) and waits for your Approval, pinned to the exact commit or hash. No agent and no `--yes` flag can approve on your behalf.

### 3. Your workflows only work in the browser

A graph in the ComfyUI editor has no API you can call from a script or an agent.

**The fix:** each Workflow gets named Params (prompt, size, seed, duration, ...) and is served as one model on an OpenAI-compatible API (images, video, speech) and as an MCP tool. A Test run checks it really produces the right output before you rely on it, and `cg serve` has a test page at `/ui` to try each one.

### 4. Moving to another machine means starting over

Rebuilding a working setup by hand means hunting down the same models and nodes again.

**The fix:** each Workflow keeps a Manifest of its models, Node packs and Approvals. Commit the Project folder, then `cg setup --from-manifest` recreates the Workflows elsewhere.

## Skills

Both skills are picked up by your agent when you ask for what they do; there's nothing to type.

- **[comfy-setup](skills/comfy-setup/SKILL.md)**: compare Templates for a Task and install one or several Workflows from Templates, files or URLs; also creates the Project folder, finds or installs ComfyUI, handles Approvals and restarts, fixes a failing Test run or Mapping, and recreates Workflows on another machine.
- **[comfy-serve](skills/comfy-serve/SKILL.md)**: start, check or restart the API and MCP server; connect Claude Code, Claude Desktop, Codex, Cursor or an OpenAI SDK script; expose the server on the network or behind an API key; give each Workflow its own MCP tool; free disk space with `cg gc`.

The skills never read `.env`, which holds your secrets; you add keys and settings to it in your own editor. `cg init` also writes Claude Code deny rules for `.env` into the Project folder's `.claude/settings.json`; other agents rely on the skills' rule.

## More

- [Glossary](GLOSSARY.md): what Workflow, Template, Task, Approval and the other terms mean.
- [Decision records](docs/adr/): why comfy-gateway works the way it does.
- [Usage guide](docs/usage.md): every setup step as a `cg` command, the downloader options and the test page.
- [Development](docs/development.md): set up a dev environment, run the checks, and write tests against the fakes.
