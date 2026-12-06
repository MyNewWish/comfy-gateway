"""Make missing node classes available: packs, Trust and Approval, install, restart.

Used by `cg setup` (classes the Source needs) and `cg setup --from-manifest`
(classes of the Manifest's Node packs). Lines::

    NODE_PACK <owner/name> classes=A,B repo=<url>
    UNKNOWN_NODE <class> workflow= detail=          (no pack provides it; exit 1)
    PACK / LISTING / FINDING / REQUIREMENT / VERDICT (the Trust report, when not approved)
    APPROVED <owner/name> commit= verdict=          (a yes typed at the terminal)
    NEEDS_APPROVAL <owner/name> commit= verdict= fix="cg approve <owner/name>@<commit>"  (exit 5)
    EXISTS <owner/name> path= detail=               (the folder is left untouched)
    SKIPPED_REQUIREMENT <owner/name> requirement= reason=torch-family|nested-file
    PIP <owner/name> requirements=N
    INSTALLED <owner/name> commit= path=
    RESTARTED ... / BUSY ...                        (see `comfy_gateway.restart`)
    STILL_MISSING <class> detail=                   (ComfyUI did not load it; exit 1)

The Manifest entry (`repo`, `commit`, `zip`, `classes`, `folder`, `approval`) is
filled in before anything stops, so `cg approve` finds it. The zip is always
GitHub's archive of the approved repo and commit: `zip` is recorded for the
reader, never trusted as a download URL.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO, cast

from comfy_gateway import trust
from comfy_gateway.comfy_client import ComfyClient, ComfyRejected, ComfyUnavailable
from comfy_gateway.commands import node_definitions
from comfy_gateway.config import REMOTE_DISABLED, Config
from comfy_gateway.manifest import Manifest
from comfy_gateway.nodes.install import (
    InstallError,
    existing_folder,
    pip_install,
    split_requirements,
    unpack_pack,
    zip_url,
)
from comfy_gateway.nodes.resolve import NodeDbError, load_node_map, match_packs
from comfy_gateway.output import ExitCode, Reporter, ask
from comfy_gateway.restart import MANUAL, RESTART_TIMEOUT, try_restart
from comfy_gateway.trust_cmd import print_pack_report


@dataclass
class Packs:
    code: ExitCode = ExitCode.OK
    entries: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    """The Manifest entries of the packs that provide the missing classes."""
    restart: bool = False
    """A pack was installed (or sits unloaded in custom_nodes): ComfyUI must restart."""


def packs_for(
    config: Config,
    workflow_id: str,
    missing: list[str],
    manifest: Manifest,
    reporter: Reporter,
) -> Packs:
    """Find (in the Manifest, else in Manager's DB) and record the packs of `missing` classes."""
    found = Packs()
    by_entry: dict[int, set[str]] = {}
    left: list[str] = []
    for cls in missing:
        entry = next((e for e in manifest.node_packs if cls in _classes(e) and _slug(e)), None)
        if entry is None:
            left.append(cls)
            continue
        by_entry.setdefault(id(entry), set()).add(cls)
        if entry not in found.entries:
            found.entries.append(entry)
    if left:
        try:
            listed = load_node_map(config.manager_db_url)
        except NodeDbError as error:
            for cls in left:
                reporter.item("UNKNOWN_NODE", cls, workflow=workflow_id, detail=str(error))
            found.code = ExitCode.ERROR
            listed = []
        matches, unknown = match_packs(left, listed) if listed else ([], [])
        for cls in unknown:
            reporter.item(
                "UNKNOWN_NODE",
                cls,
                workflow=workflow_id,
                detail="no Node pack in ComfyUI-Manager's list provides it",
            )
            found.code = ExitCode.ERROR
        for match in matches:
            key = trust.pack_key(match.repo)
            entry = next((e for e in manifest.node_packs if _key(e) == key), None)
            if entry is None:
                entry = {"repo": match.repo}
                cast(list[Any], manifest.data["node_packs"]).append(entry)
            by_entry.setdefault(id(entry), set()).update(match.classes)
            if entry not in found.entries:
                found.entries.append(entry)
    for entry in found.entries:
        covered = by_entry[id(entry)]
        entry["classes"] = sorted(set(_classes(entry)) | covered)
        reporter.item(
            "NODE_PACK", _slug(entry), classes=",".join(sorted(covered)), repo=str(entry["repo"])
        )
    return found


def install_packs(
    config: Config,
    comfy: ComfyClient,
    packs: Packs,
    reporter: Reporter,
    stdin: TextIO | None = None,
    *,
    check: bool = False,
) -> None:
    """Approve (only by a typed yes) and install the packs; sets `packs.code` / `.restart`.

    With `check`, nothing is asked or installed: each pack that needs an Approval is
    reported (Trust report and `NEEDS_APPROVAL`), and `packs.restart` says whether
    installing them would need a restart.
    """
    if packs.code != ExitCode.OK or not packs.entries:
        return
    if config.comfy_is_remote:
        reporter.item(
            "REMOTE", config.comfy_url or "-", disabled="install,restart", note=REMOTE_DISABLED
        )
        packs.code = ExitCode.ERROR
        return
    custom_nodes = _custom_nodes_dir(config, comfy)
    if custom_nodes is None:
        reporter.item(
            "NO_CUSTOM_NODES_DIR",
            "-",
            detail="ComfyUI does not report its custom_nodes folder; set COMFY_ROOT in .env",
        )
        packs.code = ExitCode.ERROR
        return
    ready: list[dict[str, Any]] = []
    for entry in packs.entries:
        slug = _slug(entry)
        name = slug.split("/")[1]
        present = existing_folder(custom_nodes, name)
        if present is not None:
            entry.setdefault("folder", present.name)
            reporter.item(
                "EXISTS",
                slug,
                path=present.as_posix(),
                detail="left untouched; ComfyUI has not loaded it yet",
            )
            packs.restart = True
            continue
        blocked = _approval(config, entry, reporter, stdin, may_ask=not check)
        if blocked is not None:
            # Errors outrank a missing Approval; keep going so every pack is reported.
            if packs.code != ExitCode.ERROR:
                packs.code = blocked
            continue
        ready.append(entry)
    if packs.code != ExitCode.OK:
        return
    if check:
        packs.restart = packs.restart or bool(ready)
        return
    for entry in ready:
        code = _install(config, entry, custom_nodes, reporter)
        if code is not None:
            packs.code = code
            return
        packs.restart = True


def reload_nodes(
    config: Config,
    comfy: ComfyClient,
    classes: list[str],
    reporter: Reporter,
    *,
    force: bool = False,
    timeout: float = RESTART_TIMEOUT,
) -> tuple[ExitCode | Literal["manual"], dict[str, Any] | None]:
    """Restart ComfyUI and check that it now knows `classes`; returns its node definitions.

    `MANUAL` (nothing printed) when `cg` has no way to restart this ComfyUI.
    """
    code = try_restart(config, reporter, force=force, timeout=timeout)
    if code == MANUAL:
        return MANUAL, None
    if code != ExitCode.OK:
        return code, None
    node_defs = node_definitions(comfy, reporter)
    if node_defs is None:
        return ExitCode.COMFY_DOWN, None
    still = sorted(c for c in classes if c not in node_defs)
    for cls in still:
        reporter.item(
            "STILL_MISSING",
            cls,
            detail="its pack is installed but ComfyUI did not load it; see ComfyUI's console "
            "(data/logs/comfyui.log when the gateway started it)",
        )
    return (ExitCode.ERROR if still else ExitCode.OK), node_defs


def manifest_classes(manifest: Manifest) -> set[str]:
    """Every node class the Manifest's Node packs provide to its Workflow."""
    return {cls for entry in manifest.node_packs for cls in _classes(entry)}


def _approval(
    config: Config,
    entry: dict[str, Any],
    reporter: Reporter,
    stdin: TextIO | None,
    *,
    may_ask: bool = True,
) -> ExitCode | None:
    """None when the pack is approved (now, or by an Approval that still matches)."""
    if trust.pack_approved(entry):
        entry["zip"] = _zip(config, entry)  # the approved repo+commit, never a stored URL
        return None
    slug = _slug(entry)
    commit = entry.get("commit")
    spec = f"{slug}@{commit}" if isinstance(commit, str) and commit else slug
    try:
        report = trust.inspect_pack(config, spec)
    except trust.TrustError as error:
        reporter.item("TRUST_ERROR", spec, detail=str(error))
        return ExitCode.ERROR
    entry["commit"] = report.commit
    entry["zip"] = _zip(config, entry)
    print_pack_report(report, reporter)
    if may_ask and ask(
        f"Approve {slug}@{report.commit} (verdict {report.verdict}) and install it into "
        "ComfyUI's custom_nodes?",
        stdin,
    ):
        trust.approve_pack(entry, report.verdict)
        reporter.item("APPROVED", slug, commit=report.commit, verdict=report.verdict)
        return None
    reporter.item(
        "NEEDS_APPROVAL",
        slug,
        commit=report.commit,
        verdict=report.verdict,
        fix=f"cg approve {slug}@{report.commit}",
    )
    return ExitCode.NEEDS_APPROVAL


def _install(
    config: Config, entry: dict[str, Any], custom_nodes: Path, reporter: Reporter
) -> ExitCode | None:
    slug = _slug(entry)
    name = slug.split("/")[1]
    target = custom_nodes / name
    logs = config.logs_dir / "node-installs.log"
    with tempfile.TemporaryDirectory(prefix="cg-pack-") as work:
        try:
            extra = unpack_pack(_zip(config, entry), target, Path(work))
        except InstallError as error:
            reporter.item("INSTALL_FAILED", slug, detail=str(error))
            return ExitCode.ERROR
    text = extra.get("requirements.txt", b"").decode("utf-8", "replace")
    requirements = split_requirements(text)
    for line, reason in requirements.skipped:
        reporter.item("SKIPPED_REQUIREMENT", slug, requirement=line, reason=reason)
    if requirements.kept:
        if config.comfy_python is None:
            _remove(target)
            reporter.item(
                "NO_PYTHON",
                slug,
                detail="COMFY_PYTHON is needed to install the pack's requirements; run `cg doctor`",
            )
            return ExitCode.ERROR
        reporter.item("PIP", slug, requirements=str(len(requirements.kept)))
        try:
            pip_install(config.comfy_python, requirements.kept, logs)
        except InstallError as error:
            _remove(target)
            reporter.item("INSTALL_FAILED", slug, detail=str(error), log=logs.as_posix())
            return ExitCode.ERROR
    entry["folder"] = name
    reporter.item("INSTALLED", slug, commit=str(entry["commit"]), path=target.as_posix())
    return None


def _remove(folder: Path) -> None:
    """Take back a folder this install created (never one that was there before)."""
    shutil.rmtree(folder, ignore_errors=True)


def _custom_nodes_dir(config: Config, comfy: ComfyClient) -> Path | None:
    try:
        paths = comfy.folder_paths()
    except (ComfyUnavailable, ComfyRejected):
        paths = None
    listed = (paths or {}).get("custom_nodes") or []
    if listed:
        return Path(listed[0])
    if config.comfy_root is not None:
        return config.comfy_root / "custom_nodes"
    return None


def _zip(config: Config, entry: dict[str, Any]) -> str:
    owner, name = _slug(entry).split("/")
    return zip_url(config.github_url, owner, name, str(entry["commit"]))


def _classes(entry: dict[str, Any]) -> list[str]:
    value: Any = entry.get("classes")
    return [str(c) for c in cast(list[Any], value)] if isinstance(value, list) else []


def _key(entry: dict[str, Any]) -> str | None:
    repo = entry.get("repo")
    return trust.pack_key(repo) if isinstance(repo, str) else None


def _slug(entry: dict[str, Any]) -> str:
    """`owner/name` as the repo spells it."""
    repo = entry.get("repo")
    if not isinstance(repo, str):
        return ""
    try:
        return trust.parse_pack(repo).slug
    except trust.TrustError:
        return ""
