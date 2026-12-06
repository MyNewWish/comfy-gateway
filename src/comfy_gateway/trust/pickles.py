"""Trust reports for pickle-format model files (`.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl`).

Before download: Hugging Face's own scan status of the file (`hf_scan_status`) and
safetensors / gguf files with the same name in the same repo (`hf_alternatives`),
which are offered first.

After download into quarantine (`<Data>/quarantine/<sha256>/<file>`, a folder
ComfyUI never reads): `inspect_pickle` runs picklescan on the file and lists every
global the pickle imports with picklescan's safety level. Verdict: `high` for a
dangerous global or an `unsafe` Hugging Face status, `review` for a suspicious
global, an unreadable file or a `suspicious` status, else `low`. The report is
saved as `<Data>/reports/models/<file>@<sha256>.json`. Nothing is unpickled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from picklescan.scanner import (  # pyright: ignore[reportMissingTypeStubs]
    scan_file_path,  # pyright: ignore[reportUnknownVariableType]
)

from comfy_gateway.config import Config
from comfy_gateway.models.catalog import basename
from comfy_gateway.models.hf import HuggingFace
from comfy_gateway.trust.verdict import report_path, save_report, worst

SAFE_FORMATS = (".safetensors", ".sft", ".gguf")
HF_SEVERITY = {"unsafe": "high", "suspicious": "review", "caution": "review"}
GLOBAL_SEVERITY = {"dangerous": "high", "suspicious": "review"}


@dataclass(frozen=True)
class Alternative:
    repo: str
    path: str
    url: str
    size: int | None
    sha256: str | None


@dataclass
class PickleReport:
    file: str
    sha256: str
    url: str | None
    path: str
    """The quarantined file."""
    hf_scan: str = "unknown"
    globals: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    scan_error: bool = False
    verdict: str = "low"
    report: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "pickle", **asdict(self)}


def quarantine_dir(config: Config) -> Path:
    return config.data_dir / "quarantine"


def quarantined(config: Config, filename: str, sha256: str) -> Path:
    """Where a pickle file with this SHA-256 waits for its Approval."""
    return quarantine_dir(config) / sha256 / basename(filename)


def hf_scan_status(hf: HuggingFace, url: str) -> str:
    """Hugging Face's scan of the file at `url`: safe, suspicious, unsafe or unknown."""
    repo, path = _repo_path(hf, url)
    if repo is None:
        return "unknown"
    info = hf.api(f"/api/models/{repo}?securityStatus=1")
    status: Any = (
        cast(dict[str, Any], info).get("securityRepoStatus") if isinstance(info, dict) else None
    )
    if not isinstance(status, dict) or not cast(dict[str, Any], status).get("scansDone"):
        return "unknown"
    for raw in cast(list[Any], cast(dict[str, Any], status).get("filesWithIssues") or []):
        issue = cast(dict[str, Any], raw) if isinstance(raw, dict) else {}
        if issue.get("path") == path:
            return str(issue.get("level") or "suspicious")
    return "safe"


def hf_alternatives(hf: HuggingFace, url: str) -> list[Alternative]:
    """Safetensors / gguf files with the same name (any extension) in the same repo."""
    repo, path = _repo_path(hf, url)
    if repo is None or path is None:
        return []
    revision = url.split("/resolve/", 1)[1].split("/", 1)[0]
    stem = basename(path).rsplit(".", 1)[0].lower()
    tree = hf.api(f"/api/models/{repo}/tree/{revision}?recursive=true")
    found: list[Alternative] = []
    for raw in cast(list[Any], tree) if isinstance(tree, list) else []:
        item = cast(dict[str, Any], raw) if isinstance(raw, dict) else {}
        other = item.get("path")
        if not isinstance(other, str) or not other.lower().endswith(SAFE_FORMATS):
            continue
        if basename(other).rsplit(".", 1)[0].lower() != stem:
            continue
        lfs: Any = item.get("lfs")
        lfs_info = cast(dict[str, Any], lfs) if isinstance(lfs, dict) else {}
        size = lfs_info.get("size", item.get("size"))
        oid = lfs_info.get("oid")
        found.append(
            Alternative(
                repo=repo,
                path=other,
                url=f"{hf.endpoint}/{repo}/resolve/{revision}/{other}",
                size=size if isinstance(size, int) else None,
                sha256=oid if isinstance(oid, str) and len(oid) == 64 else None,
            )
        )
    return found


def inspect_pickle(
    config: Config, filename: str, path: Path, sha256: str, *, url: str | None, hf_scan: str
) -> PickleReport:
    """Scan the quarantined file at `path` and save its Trust report."""
    report = PickleReport(
        file=filename, sha256=sha256, url=url, path=path.as_posix(), hf_scan=hf_scan
    )
    severities = [HF_SEVERITY.get(hf_scan, "low")]
    try:
        result: Any = scan_file_path(str(path))
    except Exception:  # picklescan raises assorted errors on malformed files
        report.scan_error = True
    else:
        report.scan_error = bool(result.scan_err)
        for item in cast(list[Any], result.globals):
            safety = str(item.safety.value).lower()
            report.globals.append(
                {"module": str(item.module), "name": str(item.name), "safety": safety}
            )
            severities.append(GLOBAL_SEVERITY.get(safety, "low"))
    if report.scan_error:
        severities.append("review")
    report.verdict = worst(severities)
    saved = report_path(config, "models", basename(filename), sha256)
    report.report = saved.as_posix()
    save_report(saved, report.to_dict())
    return report


def _repo_path(hf: HuggingFace, url: str) -> tuple[str | None, str | None]:
    repo = hf.repo_of(url)
    if repo is None:
        return None, None
    rest = url[len(hf.endpoint) + 1 + len(repo) + len("/resolve/") :]
    return repo, rest.split("/", 1)[1] if "/" in rest else None
