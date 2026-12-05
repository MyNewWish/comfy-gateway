"""`cg nodes inspect <pack>[@<commit>]` and `cg approve <pack>@<commit> | <file>@<sha256>`.

`cg nodes inspect` prints a Node pack's Trust report::

    PACK <owner/name> commit= repo= commit_url= owner= stars= last_commit= license=
    LISTING <owner/name> manager=listed|unlisted registry=listed|unlisted [registry_id= scan=]
    FINDING <owner/name> kind=<kind> at=<file>:<line> severity= url=<link> detail=
    REQUIREMENT <owner/name> kind=url_dependency|unknown_package|typosquat at= ... detail=
    VERDICT <owner/name> commit= verdict=low|review|high findings=N report=<json>
    APPROVED <owner/name> commit= workflow=   (an Approval in a Manifest pins this commit)
    NEEDS_APPROVAL <owner/name> commit= verdict= fix="cg approve <owner/name>@<commit>"

Exit 0 when approved, 5 when not, 1 when the pack cannot be reached. At a
terminal, a pack listed in a Workflow's Manifest at this commit may be approved
with a typed yes.

`cg approve` records an Approval in every Workflow Manifest whose entry pins the
same commit (Node pack) or SHA-256 (model file). It needs the Trust report of
exactly that commit / hash (`NO_REPORT` otherwise) and refuses entries pinned to
something else (`PIN_MISMATCH`). Lines: `APPROVED <subject> workflow= verdict=`.
The skill must have the user's explicit yes in chat before running it.
"""

from __future__ import annotations

import re
from typing import Any, TextIO

from comfy_gateway.config import Config, ConfigError
from comfy_gateway.models.catalog import basename
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.trust import (
    ManifestFile,
    PackReport,
    TrustError,
    approve_model,
    approve_pack,
    ask,
    inspect_pack,
    load_report,
    manifests,
    pack_approved,
    pack_key,
    parse_pack,
    report_path,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def inspect_nodes(spec: str, *, reporter: Reporter, stdin: TextIO | None = None) -> ExitCode:
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    try:
        report = inspect_pack(config, spec)
    except TrustError as error:
        reporter.item("TRUST_ERROR", spec, detail=str(error))
        return ExitCode.ERROR
    print_pack_report(report, reporter)
    files = [m for m in manifests(config) if _pack_entries(m, report.pack, report.commit)]
    approved = [
        m
        for m in files
        if any(pack_approved(e) for e in _pack_entries(m, report.pack, report.commit))
    ]
    for manifest in approved:
        reporter.item("APPROVED", report.pack, commit=report.commit, workflow=manifest.workflow)
    if approved:
        return ExitCode.OK
    if files and ask(
        f"Approve {report.pack}@{report.commit} (verdict {report.verdict}) for "
        f"{', '.join(m.workflow for m in files)}?",
        stdin,
    ):
        for manifest in files:
            for entry in _pack_entries(manifest, report.pack, report.commit):
                approve_pack(entry, report.verdict)
            manifest.save()
            reporter.item("APPROVED", report.pack, commit=report.commit, workflow=manifest.workflow)
        return ExitCode.OK
    reporter.item(
        "NEEDS_APPROVAL",
        report.pack,
        commit=report.commit,
        verdict=report.verdict,
        fix=f"cg approve {report.pack}@{report.commit}",
    )
    return ExitCode.NEEDS_APPROVAL


def print_pack_report(report: PackReport, reporter: Reporter) -> None:
    pack: dict[str, str] = {
        "commit": report.commit,
        "repo": report.repo_url,
        "commit_url": report.commit_url,
    }
    for key, value in (
        ("owner", report.owner),
        ("stars", report.stars),
        ("last_commit", report.last_commit),
        ("license", report.license),
    ):
        pack[key] = "?" if value is None else str(value)
    reporter.item("PACK", report.pack, **pack)
    listing = {"manager": report.manager, "registry": report.registry}
    if report.registry_id:
        listing["registry_id"] = report.registry_id
        listing["scan"] = report.registry_scan or "?"
    reporter.item("LISTING", report.pack, **listing)
    for finding in report.findings:
        reporter.item(
            "FINDING",
            report.pack,
            kind=finding["kind"],
            at=finding["at"],
            severity=finding["severity"],
            url=finding["url"],
            detail=finding["detail"],
        )
    for issue in report.requirements:
        reporter.item(
            "REQUIREMENT",
            report.pack,
            kind=issue["kind"],
            at=issue["at"],
            severity=issue["severity"],
            requirement=issue["requirement"],
            detail=issue["detail"],
        )
    reporter.item(
        "VERDICT",
        report.pack,
        commit=report.commit,
        verdict=report.verdict,
        findings=str(len(report.findings) + len(report.requirements)),
        report=report.report,
    )


def approve(target: str, *, reporter: Reporter) -> ExitCode:
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    subject, sep, pin = target.rpartition("@")
    if not sep or not subject or not pin:
        reporter.item("USAGE", target, detail="give <pack>@<commit> or <file>@<sha256>")
        return ExitCode.USAGE
    if _SHA256.match(pin.lower()):
        return _approve_model(config, subject, pin.lower(), reporter)
    try:
        ref = parse_pack(target)
    except TrustError as error:
        reporter.item("USAGE", target, detail=str(error))
        return ExitCode.USAGE
    assert ref.commit is not None
    return _approve_pack(config, ref.slug, ref.commit, reporter)


def _approve_pack(config: Config, pack: str, commit: str, reporter: Reporter) -> ExitCode:
    report = load_report(report_path(config, "nodes", pack, commit))
    if report is None:
        reporter.item(
            "NO_REPORT",
            f"{pack}@{commit}",
            fix=f"cg nodes inspect {pack}@{commit}, review it, then approve",
        )
        return ExitCode.ERROR
    key = pack_key(pack)
    done = 0
    code = ExitCode.OK
    for manifest in manifests(config):
        changed = False
        for entry in manifest.manifest.node_packs:
            repo = entry.get("repo")
            if not isinstance(repo, str) or pack_key(repo) != key:
                continue
            if entry.get("commit") != commit:
                reporter.item(
                    "PIN_MISMATCH",
                    pack,
                    workflow=manifest.workflow,
                    pinned=str(entry.get("commit")),
                    given=commit,
                )
                code = ExitCode.ERROR
                continue
            approve_pack(entry, str(report.get("verdict")))
            changed = True
        if changed:
            manifest.save()
            done += 1
            reporter.item(
                "APPROVED",
                pack,
                commit=commit,
                workflow=manifest.workflow,
                verdict=str(report.get("verdict")),
            )
    if not done:
        reporter.item("NOT_IN_MANIFEST", pack, commit=commit)
        return ExitCode.ERROR
    return code


def _approve_model(config: Config, file: str, sha256: str, reporter: Reporter) -> ExitCode:
    report = load_report(report_path(config, "models", basename(file), sha256))
    if report is None:
        reporter.item(
            "NO_REPORT",
            f"{file}@{sha256}",
            fix="run `cg setup` to download it into quarantine and scan it, review the "
            "report, then approve",
        )
        return ExitCode.ERROR
    done = 0
    code = ExitCode.OK
    for manifest in manifests(config):
        changed = False
        for entry in manifest.manifest.models:
            name = entry.get("filename")
            if not isinstance(name, str) or (name != file and basename(name) != basename(file)):
                continue
            if entry.get("sha256") != sha256:
                reporter.item(
                    "PIN_MISMATCH",
                    file,
                    workflow=manifest.workflow,
                    pinned=str(entry.get("sha256")),
                    given=sha256,
                )
                code = ExitCode.ERROR
                continue
            approve_model(entry, str(report.get("verdict")))
            changed = True
        if changed:
            manifest.save()
            done += 1
            reporter.item(
                "APPROVED",
                file,
                sha256=sha256,
                workflow=manifest.workflow,
                verdict=str(report.get("verdict")),
            )
    if not done:
        reporter.item("NOT_IN_MANIFEST", file, sha256=sha256)
        return ExitCode.ERROR
    return code


def _pack_entries(manifest: ManifestFile, pack: str, commit: str) -> list[dict[str, Any]]:
    key = pack_key(pack)
    return [
        e
        for e in manifest.manifest.node_packs
        if isinstance(e.get("repo"), str)
        and pack_key(str(e.get("repo"))) == key
        and e.get("commit") == commit
    ]
