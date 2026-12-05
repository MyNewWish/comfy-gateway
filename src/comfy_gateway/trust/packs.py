"""Trust reports for Node packs: provenance, listings, static scan and requirements checks.

`inspect_pack(config, spec)` resolves the pack's commit (the default branch's head
when the spec pins none), then gathers

- provenance from GitHub's API: owner, stars, last commit date, licence, links to
  the repo and the pinned commit;
- listings: ComfyUI-Manager's node list and the Comfy Registry (its scan status
  for the latest version: `NodeVersionStatusActive`, `...Flagged`, `...Banned`);
- the static scan (`trust.scan`) of the source zip at that commit, every hit with a
  link to its file and line at the commit;
- requirements.txt checks (`trust.requirements`).

The result is a `PackReport` with a low / review / high verdict, saved as JSON in
`<Data>/reports/nodes/`. Nothing in the zip is run or installed.
"""

from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any, cast

from comfy_gateway.config import Config
from comfy_gateway.trust.requirements import RequirementIssue, check_requirements, pypi_exists
from comfy_gateway.trust.scan import Finding, scan_files
from comfy_gateway.trust.verdict import report_path, save_report, worst

TIMEOUT = 30.0
MAX_ZIP_BYTES = 200 * 1024 * 1024
_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_GITHUB_PATH = re.compile(r"github\.com[/:]([^/\s]+)/([^/\s@#?]+)", re.IGNORECASE)
REGISTRY_SEVERITY = {
    "NodeVersionStatusBanned": "high",
    "NodeStatusBanned": "high",
    "NodeVersionStatusFlagged": "review",
    "NodeVersionStatusPending": "review",
    "NodeVersionStatusDeleted": "review",
}


class TrustError(Exception):
    """The pack or its source cannot be reached; no report was made."""


@dataclass(frozen=True)
class PackRef:
    owner: str
    name: str
    commit: str | None = None

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def key(self) -> str:
        return self.slug.lower()


def parse_pack(spec: str) -> PackRef:
    """`owner/name[@commit]` or a GitHub URL (`https://github.com/owner/name[.git][@commit]`)."""
    base, sep, commit = spec.strip().rpartition("@")
    if not sep:
        base, commit = spec.strip(), ""
    if commit and not _COMMIT.match(commit):
        raise TrustError(f"{commit!r} is not a commit hash (pin a full 40-character sha)")
    match = _GITHUB_PATH.search(base)
    if match is not None:
        owner, name = match.group(1), match.group(2)
    else:
        parts = base.strip("/").split("/")
        if len(parts) != 2 or not all(parts):
            raise TrustError(f"{spec!r} is not owner/name or a GitHub URL")
        owner, name = parts
    name = name.removesuffix(".git")
    return PackRef(owner, name, commit or None)


def pack_key(repo: str) -> str | None:
    """`owner/name` (lower case) of a GitHub repo URL or slug, for comparing packs."""
    try:
        return parse_pack(repo.rpartition("@")[0] if "@" in repo else repo).key
    except TrustError:
        return None


@dataclass
class PackReport:
    pack: str
    commit: str
    repo_url: str
    commit_url: str
    owner: str | None = None
    stars: int | None = None
    last_commit: str | None = None
    license: str | None = None
    manager: str = "unlisted"
    registry: str = "unlisted"
    registry_id: str | None = None
    registry_scan: str | None = None
    findings: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    requirements: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    verdict: str = "low"
    report: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "node_pack", **asdict(self)}


def inspect_pack(config: Config, spec: str | PackRef) -> PackReport:
    """Build and save the Trust report of a pack at its pinned (or current) commit."""
    ref = parse_pack(spec) if isinstance(spec, str) else spec
    info = _json(f"{config.github_api_url}/repos/{ref.owner}/{ref.name}")
    if not isinstance(info, dict):
        raise TrustError(f"GitHub does not know {ref.slug}")
    info = cast(dict[str, Any], info)
    commit_info = _json(
        f"{config.github_api_url}/repos/{ref.owner}/{ref.name}/commits/{ref.commit or 'HEAD'}"
    )
    if not isinstance(commit_info, dict):
        raise TrustError(f"GitHub does not know commit {ref.commit} of {ref.slug}")
    commit_info = cast(dict[str, Any], commit_info)
    commit = str(commit_info.get("sha") or ref.commit)
    base = f"{config.github_url}/{ref.owner}/{ref.name}"
    report = PackReport(
        pack=ref.slug,
        commit=commit,
        repo_url=base,
        commit_url=f"{base}/commit/{commit}",
        owner=_str(_dig(info, "owner", "login")),
        stars=_int(info.get("stargazers_count")),
        last_commit=_str(_dig(commit_info, "commit", "committer", "date")),
        license=_str(_dig(info, "license", "spdx_id")),
    )
    severities: list[str] = []
    _listings(config, ref, report, severities)

    files = _source(f"{base}/archive/{commit}.zip")
    for finding in scan_files(files):
        report.findings.append(_finding(finding, f"{base}/blob/{commit}"))
        severities.append(finding.severity)
    requirements = files.get("requirements.txt")
    if requirements is not None:
        text = requirements.decode("utf-8", "replace")
        for issue in check_requirements(text, pypi_exists(config.pypi_url)):
            report.requirements.append(_issue(issue, f"{base}/blob/{commit}/requirements.txt"))
            severities.append(issue.severity)

    report.verdict = worst(severities)
    path = report_path(config, "nodes", ref.slug, commit)
    report.report = path.as_posix()
    save_report(path, report.to_dict())
    return report


def _listings(config: Config, ref: PackRef, report: PackReport, severities: list[str]) -> None:
    listed = _json(f"{config.manager_db_url}/custom-node-list.json")
    nodes: Any = (
        cast(dict[str, Any], listed).get("custom_nodes") if isinstance(listed, dict) else []
    )
    for raw in cast(list[Any], nodes) if isinstance(nodes, list) else []:
        entry = cast(dict[str, Any], raw) if isinstance(raw, dict) else {}
        urls = [entry.get("reference"), *cast(list[Any], entry.get("files") or [])]
        if any(isinstance(u, str) and pack_key(u) == ref.key for u in urls):
            report.manager = "listed"
            break
    registry_id = ref.name.lower()
    node = _json(f"{config.registry_url}/nodes/{registry_id}")
    if isinstance(node, dict):
        node = cast(dict[str, Any], node)
        repository = node.get("repository")
        if isinstance(repository, str) and pack_key(repository) == ref.key:
            report.registry = "listed"
            report.registry_id = registry_id
            scan = _dig(node, "latest_version", "status") or node.get("status")
            report.registry_scan = _str(scan)
    if report.registry_scan in REGISTRY_SEVERITY:
        severities.append(REGISTRY_SEVERITY[report.registry_scan])
    if report.manager == "unlisted" and report.registry == "unlisted":
        severities.append("review")


def _source(url: str) -> dict[str, bytes]:
    """The pack's files at the commit, from GitHub's zip (top folder stripped)."""
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as reply:
            data = reply.read(MAX_ZIP_BYTES + 1)
    except (OSError, urllib.error.URLError) as error:
        raise TrustError(f"cannot download {url}: {error}") from error
    if len(data) > MAX_ZIP_BYTES:
        raise TrustError(f"{url} is larger than {MAX_ZIP_BYTES} bytes")
    files: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                path = member.filename.partition("/")[2]
                if path.endswith((".py", ".txt")):
                    files[path] = archive.read(member)
    except zipfile.BadZipFile as error:
        raise TrustError(f"{url} is not a zip file") from error
    return files


def _finding(finding: Finding, blob: str) -> dict[str, Any]:
    return {
        "kind": finding.kind,
        "severity": finding.severity,
        "at": finding.at,
        "url": f"{blob}/{finding.path}#L{finding.line}",
        "detail": finding.detail,
    }


def _issue(issue: RequirementIssue, url: str) -> dict[str, Any]:
    return {
        "kind": issue.kind,
        "severity": issue.severity,
        "at": f"requirements.txt:{issue.line}",
        "url": f"{url}#L{issue.line}",
        "requirement": issue.requirement,
        "detail": issue.detail,
    }


def _json(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as reply:
            return json.loads(reply.read())
    except (OSError, ValueError):
        return None


def _dig(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = cast(dict[str, Any], data).get(key)
    return data


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) else None
