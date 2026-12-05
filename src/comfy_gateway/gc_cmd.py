"""`cg gc --older-than <age>`: prune the gateway's own reference inputs.

Removes, for every input content hash that is older than the cutoff and not used
by a Job submitted after it:

- the Data folder's `inputs/<sha256><ext>` file, and
- the copy the gateway uploaded into ComfyUI's input folder (`<COMFY_ROOT>/input/cg/...`),
  together with its entry in the upload cache (`inputs/uploaded.json`).

Only files the gateway created are candidates: Data-folder files named by a full
SHA-256, and ComfyUI files the upload cache records under `cg/`. Everything else
in either folder is never touched. Job folders (outputs and `job.json`) are kept.
Uploads to a remote ComfyUI cannot be deleted from here and are left alone.
Never runs automatically.

Items: `REMOVED <path> where=data|comfy sha256=... bytes=...` (`WOULD_REMOVE`
with `--dry-run`), `SKIPPED comfy-inputs reason=...`, `WARN <job.json> reason=...`,
then `GC <data folder> removed=<n> kept=<n> bytes=<n> dry_run=true|false`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from comfy_gateway.config import Config, ConfigError, is_local_url
from comfy_gateway.jobs import JOB_FILE
from comfy_gateway.jobs.inputs import UPLOAD_CACHE, UPLOAD_SUBFOLDER
from comfy_gateway.output import ExitCode, Reporter

_AGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*$")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}
_STORED_NAME = re.compile(r"^([0-9a-f]{64})(\.[A-Za-z0-9]+)?$")


def parse_age(text: str) -> float:
    """Seconds in an age such as `30d`, `12h`, `90m`, `2w` or `45s`; raises ValueError."""
    match = _AGE.match(text.lower())
    if not match:
        raise ValueError(f"{text!r} is not an age like 30d, 12h, 90m, 2w or 45s")
    return float(match.group(1)) * _UNITS[match.group(2)]


@dataclass
class _Candidate:
    sha256: str
    data_file: Path | None = None
    comfy_files: list[tuple[str, Path | None]] = field(
        default_factory=list[tuple[str, Path | None]]
    )
    """(cache url, file in ComfyUI's input folder or None when it is not on this machine)."""

    def newest_mtime(self) -> float:
        files = [self.data_file, *(f for _, f in self.comfy_files)]
        times = [f.stat().st_mtime for f in files if f is not None and f.exists()]
        return max(times, default=0.0)


def collect_garbage(
    older_than: str, *, dry_run: bool, reporter: Reporter, now: float | None = None
) -> ExitCode:
    try:
        seconds = parse_age(older_than)
    except ValueError as error:
        reporter.item("BAD_AGE", older_than, detail=str(error))
        return ExitCode.USAGE
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    cutoff = (now if now is not None else time.time()) - seconds

    in_use = _inputs_of_recent_jobs(config, cutoff, reporter)
    cache_file = config.inputs_dir / UPLOAD_CACHE
    cache = _read_cache(cache_file)
    comfy_input = _local_comfy_input(config, reporter)

    candidates: dict[str, _Candidate] = {}
    if config.inputs_dir.is_dir():
        for path in sorted(config.inputs_dir.iterdir()):
            match = _STORED_NAME.match(path.name)
            if match and path.is_file():
                candidates.setdefault(match.group(1), _Candidate(match.group(1))).data_file = path
    for url, entries in cache.items():
        if comfy_input is None or not is_local_url(url):
            continue  # uploads we cannot reach stay, and so do their cache entries
        for sha256, name in entries.items():
            if not name.startswith(f"{UPLOAD_SUBFOLDER}/"):
                continue  # not a name the gateway would have chosen; leave it alone
            file = _inside(comfy_input, name)
            candidates.setdefault(sha256, _Candidate(sha256)).comfy_files.append((url, file))

    removed = kept = freed = 0
    cache_changed = False
    code = "WOULD_REMOVE" if dry_run else "REMOVED"
    for sha256, candidate in sorted(candidates.items()):
        if sha256 in in_use or candidate.newest_mtime() >= cutoff:
            kept += 1
            continue
        targets = [("data", candidate.data_file)] if candidate.data_file else []
        targets += [("comfy", f) for _, f in candidate.comfy_files if f is not None and f.exists()]
        for where, path in targets:
            assert path is not None
            size = path.stat().st_size
            if not dry_run:
                path.unlink(missing_ok=True)
            reporter.item(code, str(path), where=where, sha256=sha256, bytes=str(size))
            removed += 1
            freed += size
        for url, _ in candidate.comfy_files:
            if not dry_run and cache.get(url, {}).pop(sha256, None) is not None:
                cache_changed = True
    if cache_changed:
        _write_cache(cache_file, {url: e for url, e in cache.items() if e})

    reporter.item(
        "GC",
        str(config.data_dir),
        removed=str(removed),
        kept=str(kept),
        bytes=str(freed),
        dry_run=str(dry_run).lower(),
    )
    return ExitCode.OK


def _inputs_of_recent_jobs(config: Config, cutoff: float, reporter: Reporter) -> set[str]:
    """SHA-256 of every input used by a Job submitted at or after `cutoff`."""
    in_use: set[str] = set()
    for root in (config.outputs_dir, config.test_runs_dir):
        if not root.is_dir():
            continue
        for job_file in root.rglob(JOB_FILE):
            try:
                record: Any = json.loads(job_file.read_text(encoding="utf-8"))
                inputs = cast(dict[str, Any], record["inputs"])
                hashes = {str(cast(dict[str, Any], i)["sha256"]) for i in inputs.values()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                if job_file.stat().st_mtime >= cutoff:
                    reporter.item("WARN", str(job_file), reason="unreadable job.json")
                continue
            if _submitted_at(record, job_file) >= cutoff:
                in_use |= hashes
    return in_use


def _submitted_at(record: Any, job_file: Path) -> float:
    timings: Any = cast(dict[str, Any], record).get("timings") if isinstance(record, dict) else None
    stamp: Any = (
        cast(dict[str, Any], timings).get("submitted_at") if isinstance(timings, dict) else None
    )
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp).timestamp()
        except ValueError:
            pass
    return job_file.stat().st_mtime


def _local_comfy_input(config: Config, reporter: Reporter) -> Path | None:
    """ComfyUI's input folder when it is on this machine, else None (with a SKIPPED item)."""
    if config.comfy_is_remote:
        reporter.item(
            "SKIPPED",
            "comfy-inputs",
            reason=f"ComfyUI is remote ({config.comfy_url}); delete its input/cg files there",
        )
        return None
    if config.comfy_root is None or not (config.comfy_root / "input").is_dir():
        reporter.item(
            "SKIPPED",
            "comfy-inputs",
            reason="COMFY_ROOT is not set or has no input folder; run `cg doctor`",
        )
        return None
    return config.comfy_root / "input"


def _inside(folder: Path, name: str) -> Path | None:
    """`folder/name` if it stays inside `folder/cg`, else None."""
    path = (folder / name).resolve()
    if not path.is_relative_to((folder / UPLOAD_SUBFOLDER).resolve()):
        return None
    return path


def _read_cache(cache_file: Path) -> dict[str, dict[str, str]]:
    try:
        data: Any = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    cache: dict[str, dict[str, str]] = {}
    for url, entries in cast(dict[Any, Any], data).items():
        if isinstance(entries, dict):
            cache[str(url)] = {
                str(k): v for k, v in cast(dict[Any, Any], entries).items() if isinstance(v, str)
            }
    return cache


def _write_cache(cache_file: Path, cache: dict[str, dict[str, str]]) -> None:
    partial = cache_file.with_suffix(".gc.part")
    partial.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    partial.replace(cache_file)
