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
  a pickle-format file needs an Approval pinned to its SHA-256: without one,
  safetensors/gguf files of the same name in its Hugging Face repo are offered
  first (`ALTERNATIVE`), Hugging Face's scan status is shown (`HF_SCAN`), and the
  file is downloaded into quarantine (`<Data>/quarantine/<sha256>/`), scanned
  with picklescan (`GLOBAL` lines, `VERDICT`, report in `<Data>/reports/models/`)
  and stays there until a yes at the terminal or `cg approve <file>@<sha256>`
  (`NEEDS_APPROVAL`, exit 5); an approved file is moved out (`RELEASED`).
  A URL to the same model in another format (`--model x.ckpt=<...>/x.safetensors`)
  lands under that file's name and the graph is rewritten to it.

Then `MISSING_MODEL` lines, `PLAN` (count, bytes, free space), `VRAM` (rating
against the GPU), and only with confirmation (`--yes` or `y` at a terminal)
resumable, hash-verified downloads into the folder ComfyUI reports for the
models folder (`/internal/folder_paths`, else `COMFY_ROOT/models`). Every model
is recorded in the Manifest: filename, dest, url, size, sha256, gated, binds.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from comfy_gateway import host, trust
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.commands import node_definitions
from comfy_gateway.config import REMOTE_DISABLED, Config
from comfy_gateway.fetcher import (
    AuthRequired,
    Downloaded,
    DownloadError,
    HashMismatch,
    download,
    file_sha256,
    token_for,
)
from comfy_gateway.manifest import Manifest
from comfy_gateway.models import hub
from comfy_gateway.models.catalog import Catalog, CatalogEntry, basename
from comfy_gateway.models.hf import Gated, HuggingFace
from comfy_gateway.models.resolve import (
    MODEL_EXTENSIONS,
    PICKLE_EXTENSIONS,
    Requirement,
    combo_options,
    match,
    required_models,
    rewrite,
)
from comfy_gateway.models.vram import rate_vram
from comfy_gateway.output import ExitCode, Reporter, ask, gib, progress_meter
from comfy_gateway.values import as_int, as_str


@dataclass(frozen=True)
class DownloadPlan:
    """What a Workflow's missing models take on disk (the `PLAN` line)."""

    bytes: int
    """The downloads' total size."""
    free: int | None
    """Free space where they go; None when unknown (remote, or no models folder)."""
    files: dict[tuple[str, str], int]
    """Each missing model, `(dest, filename)`, and its size (0 when unknown)."""


@dataclass
class Prepared:
    code: ExitCode
    node_defs: dict[str, Any]
    plan: DownloadPlan | None = None
    """With `check`: the downloads planned, None when nothing is missing."""


@dataclass
class _Missing:
    requirement: Requirement
    entry: dict[str, Any]
    dest: str
    url: str
    sha256: str | None
    size: int | None
    path: Path | None = None
    name: str = ""
    """The file name it lands as (the Source's, or an alternative's with another extension)."""
    hf_scan: str | None = None
    """Set for a pickle file without Approval: it goes to quarantine and gets a Trust report."""
    quarantined: Path | None = None
    """The file already waiting in quarantine with the expected SHA-256."""

    @property
    def needs_download(self) -> bool:
        return self.quarantined is None


@dataclass
class _Blocks:
    codes: list[ExitCode] = field(default_factory=list[ExitCode])

    def add(self, code: ExitCode) -> None:
        self.codes.append(code)

    @property
    def code(self) -> ExitCode | None:
        for code in (
            ExitCode.MISSING_SECRET,
            ExitCode.NEEDS_APPROVAL,
            ExitCode.ERROR,
            ExitCode.NEEDS_CONFIRMATION,
        ):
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
    check: bool = False,
) -> Prepared:
    """Make every model the graph loads present in ComfyUI; rewrites `graph` and `manifest`.

    `confirm` is the command line that downloads (printed when confirmation is missing).
    With `check`, nothing is asked or downloaded: every blocker the download step
    would stop at is reported, and the code is the first one's.
    """
    catalog = Catalog.load(config)
    hf = HuggingFace(config.hf_endpoint, config.secret("HF_TOKEN"))
    sites = _Sites(config, hf)
    needed = required_models(graph, node_defs) if requirements is None else requirements
    folders = ModelFolders(config, comfy)
    blocks = _Blocks()
    missing: list[_Missing] = []
    known_sizes: list[int] = []

    for requirement in needed:
        entry = manifest.model(requirement.filename)
        entry["binds"] = requirement.bind_names
        known = catalog.find(requirement.filename)
        _fill(entry, known, requirement.folder_hint(graph))
        present = match(requirement.filename, requirement.options, known)
        landing = _landing_name(requirement.filename, entry.get("url"))
        if present is None and landing != requirement.filename:
            present = match(landing, requirement.options, None)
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
                elif not verify_file(requirement.filename, entry, path, reporter):
                    blocks.add(ExitCode.ERROR)
            known_sizes.append(as_int(entry.get("size")) or 0)
            continue
        item = _resolve_missing(
            requirement, entry, known, hf, workflow_id, reporter, blocks, config
        )
        if item is not None:
            missing.append(item)
            known_sizes.append(item.size or 0)

    for item in missing:
        fields = {"dest": item.dest, "url": item.url}
        if item.size is not None:
            fields["size"] = str(item.size)
        if item.sha256:
            fields["sha256"] = item.sha256
        reporter.item("MISSING_MODEL", item.requirement.filename, **fields)

    download_bytes = sum(item.size or 0 for item in missing if item.needs_download)
    download_plan = None
    if missing:
        free = None if config.comfy_is_remote else _free_space(folders, missing)
        files = {(item.dest, item.requirement.filename): item.size or 0 for item in missing}
        download_plan = DownloadPlan(download_bytes, free, files)
        plan = {"models": str(len(missing)), "bytes": str(download_bytes)}
        if free is not None:
            plan["free"] = str(free)
        reporter.item("PLAN", workflow_id, **plan)
        if free is not None and free < download_bytes:
            reporter.item("NO_SPACE", workflow_id, need=str(download_bytes), free=str(free))
            blocks.add(ExitCode.ERROR)
    rate_vram(workflow_id, manifest, known_sizes, host.probe_gpus(), reporter)

    if check:
        code = _check_downloads(
            config, folders, missing, blocks, workflow_id, yes, confirm, reporter
        )
        return Prepared(code, node_defs, download_plan)
    if (code := blocks.code) is not None:
        return Prepared(code, node_defs)
    if not missing:
        return Prepared(ExitCode.OK, node_defs)
    if config.comfy_is_remote:
        reporter.item("REMOTE", config.comfy_url or "-", disabled="download", note=REMOTE_DISABLED)
        return Prepared(ExitCode.ERROR, node_defs)
    for item in missing:
        item.path = folders.target(item.dest, item.name)
        if item.path is None:
            reporter.item(
                "NO_MODELS_DIR",
                item.requirement.filename,
                dest=item.dest,
                detail="ComfyUI does not report its model folders; set COMFY_ROOT in .env",
            )
            return Prepared(ExitCode.ERROR, node_defs)
    downloads = [item for item in missing if item.needs_download]
    if (
        downloads
        and not yes
        and not ask(f"Download {len(downloads)} model(s), {gib(download_bytes)} GiB?", stdin)
    ):
        reporter.item("CONFIRM", workflow_id, download=str(len(downloads)), confirm=confirm)
        return Prepared(ExitCode.NEEDS_CONFIRMATION, node_defs)

    landed: list[_Missing] = []
    for item in missing:
        assert item.path is not None
        if item.hf_scan is None and item.quarantined is not None:
            code = _release(item, reporter)
        elif item.hf_scan is None:
            code = _download(item, sites, reporter)
        else:
            code = _quarantine(item, config, sites, reporter, stdin)
        if code == ExitCode.NEEDS_APPROVAL:
            blocks.add(code)
            continue
        if code is not None:
            return Prepared(code, node_defs)
        landed.append(item)
    if (code := blocks.code) is not None:
        return Prepared(code, node_defs)
    missing = landed

    reloaded = node_definitions(comfy, reporter)
    if reloaded is None:
        return Prepared(ExitCode.COMFY_DOWN, node_defs)
    node_defs = reloaded
    for item in missing:
        requirement = item.requirement
        options = [o for n, i in requirement.binds for o in _options(node_defs, graph, n, i)]
        present = match(item.name, options, None)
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


def _check_downloads(
    config: Config,
    folders: ModelFolders,
    missing: list[_Missing],
    blocks: _Blocks,
    workflow_id: str,
    yes: bool,
    confirm: str,
    reporter: Reporter,
) -> ExitCode:
    """The blockers of the download step, reported without asking or downloading."""
    for item in missing:
        if item.hf_scan is not None:
            reporter.item(
                "NEEDS_APPROVAL",
                item.requirement.filename,
                reason="pickle",
                fix="setup without --check downloads it into quarantine and scans it; "
                "then approve it",
            )
            blocks.add(ExitCode.NEEDS_APPROVAL)
    if missing and config.comfy_is_remote:
        reporter.item("REMOTE", config.comfy_url or "-", disabled="download", note=REMOTE_DISABLED)
        blocks.add(ExitCode.ERROR)
    elif no_dir := [item for item in missing if folders.target(item.dest, item.name) is None]:
        for item in no_dir:
            reporter.item(
                "NO_MODELS_DIR",
                item.requirement.filename,
                dest=item.dest,
                detail="ComfyUI does not report its model folders; set COMFY_ROOT in .env",
            )
        blocks.add(ExitCode.ERROR)
    downloads = [item for item in missing if item.needs_download]
    if downloads and not yes:
        reporter.item("CONFIRM", workflow_id, download=str(len(downloads)), confirm=confirm)
        blocks.add(ExitCode.NEEDS_CONFIRMATION)
    return blocks.code or ExitCode.OK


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
    config: Config,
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
    sha256 = as_str(entry.get("sha256"))
    size = as_int(entry.get("size"))
    item = _Missing(requirement, entry, dest, url, sha256, size)
    item.name = _landing_name(filename, url)
    if not item.name.lower().endswith(PICKLE_EXTENSIONS):
        return item
    waiting = trust.quarantined(config, filename, sha256) if sha256 else None
    if waiting is not None and waiting.is_file():
        item.quarantined = waiting
    if trust.model_approved(entry):
        return item  # downloaded (or taken from quarantine) against the approved SHA-256
    # A pickle without Approval: offer safer formats first, then quarantine and scan it.
    item.hf_scan = "unknown"
    if hf.owns(url):
        for alt in trust.hf_alternatives(hf, url):
            fields = {"url": alt.url}
            if alt.size is not None:
                fields["size"] = str(alt.size)
            if alt.sha256:
                fields["sha256"] = alt.sha256
            fields["fix"] = f"cg setup <source> --model {filename}={alt.url}"
            reporter.item("ALTERNATIVE", filename, **fields)
        item.hf_scan = trust.hf_scan_status(hf, url)
        reporter.item("HF_SCAN", filename, status=item.hf_scan)
    return item


def _landing_name(filename: str, url: Any) -> str:
    """The Source's file name, or, for a URL to the same model in another format
    (`--model x.ckpt=<...>/x.safetensors`), that name with the URL's extension."""
    if not isinstance(url, str):
        return filename
    remote = basename(url.split("?", 1)[0])
    remote_ext = remote.rsplit(".", 1)[-1].lower() if "." in remote else ""
    own_ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if remote_ext == own_ext or not f".{remote_ext}".endswith(MODEL_EXTENSIONS):
        return filename
    folder = filename.replace("\\", "/").rpartition("/")[0]
    return f"{folder}/{remote}" if folder else remote


def _quarantine(
    item: _Missing,
    config: Config,
    sites: _Sites,
    reporter: Reporter,
    stdin: TextIO | None,
) -> ExitCode | None:
    """Download a pickle file into quarantine, scan it and report; release it on a typed yes."""
    filename = item.requirement.filename
    if item.quarantined is None:
        incoming = trust.quarantine_dir(config) / "incoming" / basename(filename)
        landed = _fetch(item, incoming, sites, reporter)
        if isinstance(landed, ExitCode):
            return landed
        item.sha256 = landed.sha256
        item.entry["sha256"] = item.sha256
        item.entry.setdefault("size", landed.size)
        item.quarantined = trust.quarantined(config, filename, item.sha256)
        item.quarantined.parent.mkdir(parents=True, exist_ok=True)
        incoming.replace(item.quarantined)
        reporter.item(
            "DOWNLOADED",
            filename,
            path=item.quarantined.as_posix(),
            sha256=item.sha256,
            size=str(item.quarantined.stat().st_size),
            quarantine="yes",
        )
    assert item.sha256 is not None
    report = trust.inspect_pickle(
        config,
        filename,
        item.quarantined,
        item.sha256,
        url=item.url,
        hf_scan=item.hf_scan or "unknown",
    )
    for found in report.globals:
        reporter.item(
            "GLOBAL",
            filename,
            **{"import": f"{found['module']}.{found['name']}", "safety": found["safety"]},
        )
    if report.scan_error:
        reporter.item("SCAN_ERROR", filename, detail="picklescan could not read the file")
    reporter.item(
        "VERDICT", filename, sha256=item.sha256, verdict=report.verdict, report=report.report
    )
    if ask(
        f"Approve {filename} (sha256 {item.sha256}, verdict {report.verdict}) and move it "
        "into ComfyUI's models folder?",
        stdin,
    ):
        trust.approve_model(item.entry, report.verdict)
        reporter.item("APPROVED", filename, sha256=item.sha256, verdict=report.verdict)
        return _release(item, reporter)
    reporter.item(
        "NEEDS_APPROVAL",
        filename,
        reason="pickle",
        sha256=item.sha256,
        verdict=report.verdict,
        report=report.report,
        fix=f"review the report, then: cg approve {filename}@{item.sha256}",
    )
    return ExitCode.NEEDS_APPROVAL


def _release(item: _Missing, reporter: Reporter) -> ExitCode | None:
    """Move an approved file out of quarantine into the models folder, hash checked again."""
    assert item.quarantined is not None and item.path is not None
    actual = file_sha256(item.quarantined)
    if actual != item.sha256:
        reporter.item(
            "HASH_MISMATCH",
            item.requirement.filename,
            path=item.quarantined.as_posix(),
            expected=str(item.sha256),
            actual=actual,
        )
        return ExitCode.ERROR
    item.path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(item.quarantined), str(item.path))
    reporter.item("RELEASED", item.requirement.filename, sha256=actual, path=item.path.as_posix())
    return None


class _Sites:
    """Who gets which token: HF_TOKEN for HF_ENDPOINT, CIVITAI_TOKEN for Civitai only."""

    def __init__(self, config: Config, hf: HuggingFace) -> None:
        self.hf = hf
        self.config = config
        self.civitai_url = config.civitai_url
        civitai = config.secret("CIVITAI_TOKEN")
        self.tokens = {**hf.tokens, **({config.civitai_url: civitai} if civitai else {})}

    def missing_secret(self, item: _Missing, reporter: Reporter) -> ExitCode:
        """Report the secret a refused download needs."""
        filename = item.requirement.filename
        if token_for(item.url, {self.civitai_url: "-"}) is not None:
            had = self.civitai_url in self.tokens
            reporter.item(
                "MISSING_SECRET",
                "CIVITAI_TOKEN",
                file=filename,
                url=item.url,
                fix="CIVITAI_TOKEN in .env has no access to it"
                if had
                else "put CIVITAI_TOKEN=<your Civitai API key> in .env",
            )
            return ExitCode.MISSING_SECRET
        licence = item.entry.get("gated") or self.hf.licence_page(item.url)
        item.entry["gated"] = licence
        reporter.item("MISSING_SECRET", "HF_TOKEN", file=filename, url=str(licence))
        return ExitCode.MISSING_SECRET


def _fetch(item: _Missing, dest: Path, sites: _Sites, reporter: Reporter) -> Downloaded | ExitCode:
    filename = item.requirement.filename
    try:
        if sites.config.downloader == "hf" and sites.hf.owns(item.url):
            return hub.download(
                item.url,
                dest,
                sha256=item.sha256,
                endpoint=sites.hf.endpoint,
                token=sites.hf.token,
                staging=sites.config.data_dir / "downloads" / "hf",
            )
        return download(
            item.url,
            dest,
            sha256=item.sha256,
            size=item.size,
            tokens=sites.tokens,
            workers=sites.config.download_workers,
            progress=progress_meter(filename),
        )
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
        return sites.missing_secret(item, reporter)
    except DownloadError as error:
        reporter.item("DOWNLOAD_FAILED", filename, url=item.url, detail=str(error))
        return ExitCode.ERROR


def _download(item: _Missing, sites: _Sites, reporter: Reporter) -> ExitCode | None:
    assert item.path is not None
    filename = item.requirement.filename
    landed = _fetch(item, item.path, sites, reporter)
    if isinstance(landed, ExitCode):
        return landed
    # Without a known hash the one computed before the move is recorded, so later
    # installs (`--from-manifest`, `--verify-existing`) are verified against it.
    item.sha256 = landed.sha256
    item.entry["sha256"] = landed.sha256
    item.entry.setdefault("size", landed.size)
    reporter.item(
        "DOWNLOADED",
        filename,
        path=item.path.as_posix(),
        sha256=landed.sha256,
        size=str(landed.size),
    )
    return None


def verify_file(
    filename: str, entry: dict[str, Any], path: Path | None, reporter: Reporter
) -> bool:
    """`VERIFIED` / `HASH_MISMATCH` (False) / `UNVERIFIED` for a model file and its entry."""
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


def _free_space(folders: ModelFolders, missing: list[_Missing]) -> int | None:
    for item in missing:
        target = folders.target(item.dest, item.requirement.filename)
        if target is None:
            continue
        probe = target.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return host.disk_free(probe)
    return None


def _options(node_defs: dict[str, Any], graph: dict[str, Any], node: str, name: str) -> list[str]:
    return combo_options(node_defs, str(graph[node].get("class_type")), name) or []


class ModelFolders:
    """Where ComfyUI keeps each models folder on this machine.

    Asks ComfyUI (`/internal/folder_paths`) when it answers, else `COMFY_ROOT/models`.
    """

    def __init__(self, config: Config, comfy: ComfyClient | None) -> None:
        self._config = config
        self._comfy = comfy
        self._paths: dict[str, list[str]] | None = None
        self._loaded = False

    def _dirs(self, folder: str) -> list[Path]:
        if self._config.comfy_is_remote:
            return []
        if not self._loaded and self._comfy is not None:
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
