"""The models step of `cg setup`: match, resolve, plan, download, rewrite, record.

For each model file the graph loads:

- present in ComfyUI's loader options (by name, alternative name or `accept`
  pattern) -> `REUSED <file> as=<name>` when the graph is rewritten to another
  name; with `--verify-existing` its SHA-256 is checked (`VERIFIED`/`HASH_MISMATCH`);
- missing -> the URL comes from the workflow's own links (and the Manifest),
  then the Catalog, then a Hugging Face filename search in trusted orgs
  (`CANDIDATE` lines and `CHOOSE`, never picked automatically), else `UNRESOLVED`;
  size and SHA-256 come from the same places or Hugging Face's LFS metadata;
  a gated file without access stops with `MISSING_SECRET HF_TOKEN`;
  a pickle-format file needs an Approval pinned to its SHA-256 (`NEEDS_APPROVAL`).

Then `MISSING_MODEL` lines, `PLAN` (count, bytes, free space), `VRAM` (rating
against the GPU), and only with confirmation (`--yes` or `y` at a terminal)
resumable, hash-verified downloads into the folder ComfyUI reports for the
models folder (`/internal/folder_paths`, else `COMFY_ROOT/models`). Every model
is recorded in the Manifest: filename, dest, url, size, sha256, gated, binds.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, cast

from comfy_gateway import host
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import REMOTE_DISABLED, Config
from comfy_gateway.fetcher import AuthRequired, DownloadError, HashMismatch, download, file_sha256
from comfy_gateway.manifest import Manifest
from comfy_gateway.models.catalog import Catalog, CatalogEntry, basename
from comfy_gateway.models.hf import Gated, HuggingFace
from comfy_gateway.models.resolve import (
    Requirement,
    combo_options,
    match,
    required_models,
    rewrite,
)
from comfy_gateway.output import ExitCode, Reporter

GIB = 1024**3
VRAM_OVERHEAD = 1.15
"""Weights plus activations: a GPU with this much more VRAM than the models is `ok`."""
VRAM_TIGHT = 0.7
"""Down to this share of the models' size, offloading usually still works: `tight`."""


@dataclass
class Prepared:
    code: ExitCode
    node_defs: dict[str, Any]


@dataclass
class _Missing:
    requirement: Requirement
    entry: dict[str, Any]
    dest: str
    url: str
    sha256: str | None
    size: int | None
    path: Path | None = None


@dataclass
class _Blocks:
    codes: list[ExitCode] = field(default_factory=list[ExitCode])

    def add(self, code: ExitCode) -> None:
        self.codes.append(code)

    @property
    def code(self) -> ExitCode | None:
        for code in (ExitCode.MISSING_SECRET, ExitCode.NEEDS_APPROVAL, ExitCode.ERROR):
            if code in self.codes:
                return code
        return None


def prepare_models(
    *,
    config: Config,
    comfy: ComfyClient,
    workflow_id: str,
    graph: dict[str, Any],
    node_defs: dict[str, Any],
    manifest: Manifest,
    reporter: Reporter,
    yes: bool,
    verify_existing: bool,
    confirm: str,
    requirements: list[Requirement] | None = None,
    stdin: TextIO | None = None,
) -> Prepared:
    """Make every model the graph loads present in ComfyUI; rewrites `graph` and `manifest`.

    `confirm` is the command line that downloads (printed when confirmation is missing).
    """
    catalog = Catalog.load(config)
    hf = HuggingFace(config.hf_endpoint, config.secret("HF_TOKEN"))
    needed = required_models(graph, node_defs) if requirements is None else requirements
    folders = _Folders(config, comfy)
    blocks = _Blocks()
    missing: list[_Missing] = []
    total_known = 0

    for requirement in needed:
        entry = manifest.model(requirement.filename)
        entry["binds"] = requirement.bind_names
        known = catalog.find(requirement.filename)
        _fill(entry, known, requirement.folder_hint(graph))
        present = match(requirement.filename, requirement.options, known)
        if present is not None:
            if present != requirement.filename or any(
                graph[n]["inputs"][i] != present for n, i in requirement.binds
            ):
                rewrite(graph, requirement, present)
                reporter.item(
                    "REUSED",
                    requirement.filename,
                    **{"as": present, "node": ",".join(requirement.bind_names)},
                )
            path = folders.find(entry.get("dest"), present)
            if path is not None and "size" not in entry:
                entry["size"] = path.stat().st_size
            if verify_existing:
                if basename(present) != basename(requirement.filename):
                    reporter.item("UNVERIFIED", requirement.filename, reason="another file in use")
                elif not _verify(requirement.filename, entry, path, reporter):
                    blocks.add(ExitCode.ERROR)
            total_known += _int(entry.get("size"))
            continue
        item = _resolve_missing(requirement, entry, known, hf, workflow_id, reporter, blocks)
        if item is not None:
            missing.append(item)
            total_known += item.size or 0

    for item in missing:
        fields = {"dest": item.dest, "url": item.url}
        if item.size is not None:
            fields["size"] = str(item.size)
        if item.sha256:
            fields["sha256"] = item.sha256
        reporter.item("MISSING_MODEL", item.requirement.filename, **fields)

    download_bytes = sum(item.size or 0 for item in missing)
    if missing:
        free = None if config.comfy_is_remote else _free_space(folders, missing)
        plan = {"models": str(len(missing)), "bytes": str(download_bytes)}
        if free is not None:
            plan["free"] = str(free)
        reporter.item("PLAN", workflow_id, **plan)
        if free is not None and free < download_bytes:
            reporter.item("NO_SPACE", workflow_id, need=str(download_bytes), free=str(free))
            blocks.add(ExitCode.ERROR)
    _rate_vram(workflow_id, manifest, total_known, reporter)

    if (code := blocks.code) is not None:
        return Prepared(code, node_defs)
    if not missing:
        return Prepared(ExitCode.OK, node_defs)
    if config.comfy_is_remote:
        reporter.item("REMOTE", config.comfy_url or "-", disabled="download", note=REMOTE_DISABLED)
        return Prepared(ExitCode.ERROR, node_defs)
    for item in missing:
        item.path = folders.target(item.dest, item.requirement.filename)
        if item.path is None:
            reporter.item(
                "NO_MODELS_DIR",
                item.requirement.filename,
                dest=item.dest,
                detail="ComfyUI does not report its model folders; set COMFY_ROOT in .env",
            )
            return Prepared(ExitCode.ERROR, node_defs)
    if not yes and not _ask(len(missing), download_bytes, stdin or sys.stdin):
        reporter.item("CONFIRM", workflow_id, download=str(len(missing)), confirm=confirm)
        return Prepared(ExitCode.NEEDS_CONFIRMATION, node_defs)

    for item in missing:
        assert item.path is not None
        code = _download(item, hf, reporter)
        if code is not None:
            return Prepared(code, node_defs)

    try:
        node_defs = comfy.object_info()
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", comfy.url, detail=str(error))
        return Prepared(ExitCode.COMFY_DOWN, node_defs)
    for item in missing:
        requirement = item.requirement
        options = [o for n, i in requirement.binds for o in _options(node_defs, graph, n, i)]
        present = match(requirement.filename, options, None)
        if present is None:
            reporter.item(
                "NOT_LISTED",
                requirement.filename,
                path=str(item.path),
                detail="downloaded, but ComfyUI does not list it for its loader",
            )
            return Prepared(ExitCode.ERROR, node_defs)
        if present != requirement.filename or any(
            graph[n]["inputs"][i] != present for n, i in requirement.binds
        ):
            rewrite(graph, requirement, present)
    return Prepared(ExitCode.OK, node_defs)


def _fill(entry: dict[str, Any], known: CatalogEntry | None, folder: str | None) -> None:
    """Complete a Manifest entry from the Catalog; what the entry already says wins.

    Only an entry for the same file name lends its URL and hash: one found by an
    alternative name or pattern describes another file.
    """
    if known is not None and basename(known.filename) == basename(entry["filename"]):
        for key, value in (
            ("dest", known.dest),
            ("url", known.url),
            ("size", known.size),
            ("sha256", known.sha256),
            ("gated", known.gated),
        ):
            if value is not None:
                entry.setdefault(key, value)
    if folder:
        entry.setdefault("dest", folder)


def _resolve_missing(
    requirement: Requirement,
    entry: dict[str, Any],
    known: CatalogEntry | None,
    hf: HuggingFace,
    workflow_id: str,
    reporter: Reporter,
    blocks: _Blocks,
) -> _Missing | None:
    filename = requirement.filename
    dest = entry.get("dest")
    url = entry.get("url")
    if not isinstance(url, str) or not url:
        candidates = hf.search(filename)
        if candidates:
            for number, candidate in enumerate(candidates, 1):
                fields = {"n": str(number), "repo": candidate.repo, "path": candidate.path}
                if candidate.size is not None:
                    fields["size"] = str(candidate.size)
                if candidate.sha256:
                    fields["sha256"] = candidate.sha256
                fields["url"] = candidate.url
                reporter.item("CANDIDATE", filename, **fields)
            reporter.item(
                "CHOOSE",
                filename,
                candidates=str(len(candidates)),
                fix=f"cg setup <source> --model {filename}=<url>",
            )
        else:
            reporter.item(
                "UNRESOLVED",
                filename,
                dest=str(dest or "?"),
                fix=f"set models[{filename}].url in workflows/{workflow_id}/manifest.json, "
                f"or pass --model {filename}=<url>",
            )
        blocks.add(ExitCode.ERROR)
        return None
    if not isinstance(dest, str) or not dest:
        reporter.item(
            "UNRESOLVED",
            filename,
            dest="?",
            fix=f"set models[{filename}].dest (the ComfyUI models folder) in "
            f"workflows/{workflow_id}/manifest.json",
        )
        blocks.add(ExitCode.ERROR)
        return None
    if hf.owns(url):
        try:
            info = hf.file_info(url)
        except Gated as gated:
            licence = entry.get("gated") if isinstance(entry.get("gated"), str) else None
            entry["gated"] = licence or gated.licence
            reporter.item(
                "MISSING_SECRET",
                "HF_TOKEN",
                file=filename,
                url=entry["gated"],
                fix="accept the licence there, then put HF_TOKEN=<token> in .env"
                if not gated.had_token
                else "HF_TOKEN in .env has no access: accept the licence there with its account",
            )
            blocks.add(ExitCode.MISSING_SECRET)
            return None
        if info.size is not None:
            entry.setdefault("size", info.size)
        if info.sha256:
            entry.setdefault("sha256", info.sha256)
    sha256 = entry.get("sha256") if isinstance(entry.get("sha256"), str) else None
    size = entry.get("size") if isinstance(entry.get("size"), int) else None
    if requirement.is_pickle and not _approved(entry, sha256):
        reporter.item(
            "NEEDS_APPROVAL",
            filename,
            reason="pickle",
            sha256=sha256 or "?",
            detail="pickle-format files can run code; they need a Trust report and Approval",
        )
        blocks.add(ExitCode.NEEDS_APPROVAL)
        return None
    return _Missing(requirement, entry, dest, url, sha256, size)


def _approved(entry: dict[str, Any], sha256: str | None) -> bool:
    approval: Any = entry.get("approval")
    if not isinstance(approval, dict) or sha256 is None:
        return False
    return cast(dict[str, Any], approval).get("sha256") == sha256


def _download(item: _Missing, hf: HuggingFace, reporter: Reporter) -> ExitCode | None:
    assert item.path is not None
    filename = item.requirement.filename
    try:
        download(item.url, item.path, sha256=item.sha256, size=item.size, tokens=hf.tokens)
    except HashMismatch as mismatch:
        reporter.item(
            "HASH_MISMATCH",
            filename,
            url=item.url,
            expected=mismatch.expected,
            actual=mismatch.actual,
        )
        return ExitCode.ERROR
    except AuthRequired:
        licence = item.entry.get("gated") or hf.licence_page(item.url)
        item.entry["gated"] = licence
        reporter.item("MISSING_SECRET", "HF_TOKEN", file=filename, url=str(licence))
        return ExitCode.MISSING_SECRET
    except DownloadError as error:
        reporter.item("DOWNLOAD_FAILED", filename, url=item.url, detail=str(error))
        return ExitCode.ERROR
    if item.sha256 is None:
        item.sha256 = file_sha256(item.path)
        item.entry["sha256"] = item.sha256
    item.entry.setdefault("size", item.path.stat().st_size)
    reporter.item(
        "DOWNLOADED",
        filename,
        path=item.path.as_posix(),
        sha256=item.sha256,
        size=str(item.path.stat().st_size),
    )
    return None


def _verify(filename: str, entry: dict[str, Any], path: Path | None, reporter: Reporter) -> bool:
    expected = entry.get("sha256")
    if path is None or not isinstance(expected, str):
        reporter.item(
            "UNVERIFIED",
            filename,
            reason="no local file" if path is None else "no sha256 known",
        )
        return True
    actual = file_sha256(path)
    if actual != expected:
        reporter.item(
            "HASH_MISMATCH", filename, path=path.as_posix(), expected=expected, actual=actual
        )
        return False
    reporter.item("VERIFIED", filename, path=path.as_posix(), sha256=actual)
    return True


def _rate_vram(workflow_id: str, manifest: Manifest, model_bytes: int, reporter: Reporter) -> None:
    override: Any = manifest.data.get("min_vram_gb")
    need_gb = (
        float(override)
        if isinstance(override, (int, float))
        else round(model_bytes / GIB * VRAM_OVERHEAD, 1)
    )
    if model_bytes <= 0 and not isinstance(override, (int, float)):
        return
    gpus = host.probe_gpus()
    if not gpus:
        reporter.item("VRAM", workflow_id, need_gb=f"{need_gb:g}", rating="unknown")
        return
    have_gb = round(max(g.vram_mib for g in gpus) / 1024, 1)
    if have_gb >= need_gb:
        rating = "ok"
    elif have_gb >= need_gb * VRAM_TIGHT:
        rating = "tight"
    else:
        rating = "insufficient"
    reporter.item("VRAM", workflow_id, need_gb=f"{need_gb:g}", gpu_gb=f"{have_gb:g}", rating=rating)


def _ask(count: int, size: int, stdin: TextIO) -> bool:
    if not stdin.isatty():
        return False
    print(f"Download {count} model(s), {size / GIB:.1f} GiB? [y/N] ", end="", file=sys.stderr)
    sys.stderr.flush()
    return stdin.readline().strip().lower() in ("y", "yes")


def _free_space(folders: _Folders, missing: list[_Missing]) -> int | None:
    for item in missing:
        target = folders.target(item.dest, item.requirement.filename)
        if target is None:
            continue
        probe = target.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return shutil.disk_usage(probe).free
    return None


def _options(node_defs: dict[str, Any], graph: dict[str, Any], node: str, name: str) -> list[str]:
    return combo_options(node_defs, str(graph[node].get("class_type")), name) or []


def _int(value: Any) -> int:
    return value if isinstance(value, int) else 0


class _Folders:
    """Where ComfyUI keeps each models folder on this machine."""

    def __init__(self, config: Config, comfy: ComfyClient) -> None:
        self._config = config
        self._comfy = comfy
        self._paths: dict[str, list[str]] | None = None
        self._loaded = False

    def _dirs(self, folder: str) -> list[Path]:
        if self._config.comfy_is_remote:
            return []
        if not self._loaded:
            self._loaded = True
            try:
                self._paths = self._comfy.folder_paths()
            except ComfyUnavailable:
                self._paths = None
        dirs = [Path(p) for p in (self._paths or {}).get(folder, [])]
        if not dirs and self._config.comfy_root is not None:
            dirs = [self._config.comfy_root / "models" / folder]
        return dirs

    def target(self, dest: str, filename: str) -> Path | None:
        """Where a download of `filename` into `dest` (`folder[/subfolder]`) goes."""
        folder, _, sub = dest.replace("\\", "/").partition("/")
        dirs = self._dirs(folder)
        if not dirs:
            return None
        base = dirs[0] / sub if sub else dirs[0]
        return base / filename.replace("\\", "/")

    def find(self, dest: Any, name: str) -> Path | None:
        """The local file ComfyUI lists as `name` in `dest`'s folder, if it can be found."""
        if not isinstance(dest, str):
            return None
        folder = dest.replace("\\", "/").partition("/")[0]
        for directory in self._dirs(folder):
            path = directory / name.replace("\\", "/")
            if path.is_file():
                return path
        return None
