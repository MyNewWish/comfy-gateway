# 5. Trust reports and explicit Approval for code-executing artifacts

Status: accepted (2026-12-05)

## Context
Node packs run arbitrary Python, and pickle-format model files (`.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl`) can too. An LLM driving setup must not be able to install them on its own judgement.

## Decision
Before install, produce a Trust report: provenance links, static scan of the pack at its pinned commit, requirements checks, Hugging Face scan status and a picklescan of quarantined pickle files, ending in a low / review / high verdict. Nothing is installed without an Approval: the skill must get an explicit yes from the user in chat before running `cg approve`; the CLI prompts interactively; `--yes` never approves anything new. Approvals are pinned to commit or SHA-256 in the Manifest and void on change. Safetensors/gguf alternatives are preferred.

## Consequences
Setup has a mandatory human step for new code-executing artifacts. Recreating an environment from a Manifest needs no new Approvals unless something changed.
