# 4. SHA-256 Manifests, not MD5

Status: accepted (2026-12-05)

## Context
Workflows must be reproducible on another machine, which needs a download link and an integrity hash for every model.

## Decision
Each Manifest records URL, size, SHA-256 and destination per model. SHA-256 is available without downloading from Hugging Face LFS metadata, ComfyUI templates and IV Studio's catalog. Files are verified after download; hashing already-present files is opt-in (`--verify-existing`).

## Consequences
No MD5 anywhere. Present files are trusted by name unless the user asks for verification.
