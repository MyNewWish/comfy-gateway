# 1. Python and uv for everything

Status: accepted (2026-12-05)

## Context
The gateway must install custom nodes into ComfyUI's Python, scan pickle files, talk to Hugging Face and run an MCP server. IV Studio's ComfyUI code is JavaScript inside an Electron app.

## Decision
Write the gateway in Python 3.10+ and require `uv` (it installs Python if missing and manages the Project folder's venv). Port the useful IV Studio logic rather than sharing it.

## Consequences
Users need nothing beyond what ComfyUI already implies plus `uv`. IV Studio fixes do not flow over automatically; the two codebases diverge.
