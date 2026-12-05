"""Approvals: the user's yes, pinned in the Manifest to a commit or a SHA-256.

A Node pack entry (`manifest["node_packs"][i]`) is approved when
`entry["approval"]` names the entry's `commit` and its `repo` (as `owner/name`,
case ignored); a model entry (`manifest["models"][i]`) when
`entry["approval"]["sha256"] == entry["sha256"]`. Any change of the pinned
repository, commit or hash voids the Approval: there is no other
state to reset. An Approval is only ever written by `cg approve` or by a yes typed
at the interactive prompt, never by `--yes` and never from a verdict.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO, cast

from comfy_gateway.config import Config
from comfy_gateway.manifest import Manifest, ManifestError
from comfy_gateway.trust.packs import pack_key
from comfy_gateway.workflows import MANIFEST_FILE


def pack_approved(entry: dict[str, Any]) -> bool:
    commit = entry.get("commit")
    repo = _repo_key(entry)
    approval = _approval(entry)
    return (
        isinstance(commit, str)
        and bool(commit)
        and repo is not None
        and approval.get("commit") == commit
        and approval.get("repo") == repo
    )


def model_approved(entry: dict[str, Any]) -> bool:
    sha256 = entry.get("sha256")
    return isinstance(sha256, str) and bool(sha256) and _approval(entry).get("sha256") == sha256


def approve_pack(entry: dict[str, Any], verdict: str) -> None:
    entry["approval"] = {
        "at": _now(),
        "repo": _repo_key(entry),
        "commit": entry["commit"],
        "verdict": verdict,
    }


def approve_model(entry: dict[str, Any], verdict: str) -> None:
    entry["approval"] = {"at": _now(), "sha256": entry["sha256"], "verdict": verdict}


@dataclass
class ManifestFile:
    workflow: str
    path: Path
    manifest: Manifest

    def save(self) -> None:
        self.manifest.save(self.path)


def manifests(config: Config) -> Iterator[ManifestFile]:
    """Every readable Workflow Manifest in the Project folder, by Workflow id."""
    if not config.workflows_dir.is_dir():
        return
    for folder in sorted(config.workflows_dir.iterdir()):
        path = folder / MANIFEST_FILE
        if not path.is_file():
            continue
        try:
            yield ManifestFile(folder.name, path, Manifest.load(path))
        except ManifestError:
            continue


def ask(question: str, stdin: TextIO | None = None) -> bool:
    """A yes typed at a terminal; anything else (or no terminal) is no."""
    stream = stdin or sys.stdin
    if not stream.isatty():
        return False
    print(f"{question} [y/N] ", end="", file=sys.stderr)
    sys.stderr.flush()
    return stream.readline().strip().lower() in ("y", "yes")


def _repo_key(entry: dict[str, Any]) -> str | None:
    repo = entry.get("repo")
    return pack_key(repo) if isinstance(repo, str) else None


def _approval(entry: dict[str, Any]) -> dict[str, Any]:
    value: Any = entry.get("approval")
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
