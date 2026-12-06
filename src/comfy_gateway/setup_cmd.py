"""`cg setup <source>...`: turn Sources into Workflow folders and prove them with Test runs.

With several Sources (mixed: files, `template:<name>`, URLs), every Source is
checked first; one with blockers is dropped (`DROPPED blockers=`, with its check
lines) and the rest install one after another, a failure not stopping the others.
The end summary has one line per Source: `READY`, `INSTALLED_UNTESTED`,
`RESTART_PENDING`, `FAILED reason=` or `DROPPED`.
At a terminal, Approvals and download confirmations are not blockers: the install
phase asks for them. The steps below are those of one Source.

The pipeline, one step after another (later tickets slot in where marked):

1. read the Source (file, `template:<name>` or URL; JSON, PNG or WebP);
2. node classes ComfyUI does not know -> `MISSING_NODE`, then (`comfy_gateway.nodes`)
   their Node packs from ComfyUI-Manager's node database, a Trust report and the
   user's Approval for each (the Manifest entry is written before stopping with
   `NEEDS_APPROVAL`) and install from the pinned zip. ComfyUI loads them only
   after a restart, which needs the user's consent (`--restart`): one restart
   after every Source's installs (refused while prompts are queued unless
   `--force`), then steps 3-7 of those Sources. Without consent, or when `cg`
   cannot restart this ComfyUI (`method=manual`), one `RESTART_NEEDED` line
   says how to go on and those Sources end as `RESTART_PENDING`;
3. convert to API format with ComfyUI's node definitions;
4. models (`models.prepare_models`): match loader options, resolve URLs
   (workflow links -> Catalog -> Hugging Face search), plan, download with
   confirmation (`--yes`), rewrite file names in the graph, record the Manifest;
   a blocked models step still writes the Workflow folder (so a URL can be put
   in its Manifest) and stops before validation;
5. write `workflows/<id>/` (workflow.json, manifest.json) and generate the
   Mapping, merging with an existing one so user edits survive (`CONFLICT` lines);
6. validate the Mapping against the node definitions;
7. a Test run (`cg test`) at the Test level (`--test`; by default `standard` for
   a Predefined Template, `template:<name>`, and `quick` for a Custom Workflow),
   then `READY <id> dir=<folder>`; with `--test skip` there is no Test run and
   the Workflow, still served but marked untested, ends as `INSTALLED_UNTESTED`.

That is the install phase (`install_node_packs`, then `finish_source`), which
stops at its first blocker.
The check phase (`check_source`, `cg setup --check`) walks steps 1, 2 and 4
without side effects: nothing is asked, downloaded or installed and no Workflow
folder is written. It reports every blocker (exit codes 1, 4, 5 and 9) and
returns the first one's code, or 0 when the Source is ready to install.
Over several Sources, disk space is checked for all their downloads together
(a model they share counts once): a Source whose downloads no longer fit after
the earlier ones' gets `NO_SPACE`, at `--check` and before installing alike.
`cg setup --check` prints every Source's blockers, a `DISK total` line, then
`BLOCKED <id> blockers=` or `CLEAR <id>` per Source.

`cg setup --from-manifest [id]` recreates the Node packs and models of existing
Workflows (all, or one) from their Manifests on this ComfyUI: install the packs
whose classes ComfyUI lacks (reusing Approvals that still match the pinned
commit; one restart for all with `--restart`, else `RESTART_NEEDED`), download
what is missing, verify hashes, rewrite file names to what this ComfyUI lists.

Exit codes: 1 unreadable Source, unknown node classes, failed pack install,
unresolved model or failed download, 4 missing secret (gated model), 5 a Node
pack or pickle model needs Approval, 6 invalid Mapping, 7 ComfyUI down, 8 failed
Test run, 9 downloads await confirmation, 10 ComfyUI busy (restart refused).
"""

from __future__ import annotations

import copy
import io
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TextIO, cast

from comfy_gateway import mapping, templates
from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.commands import load_config, node_definitions, require_comfy
from comfy_gateway.config import Config
from comfy_gateway.jsonfile import write_json
from comfy_gateway.levels import SKIP
from comfy_gateway.manifest import Manifest, ManifestError
from comfy_gateway.mapping import MappingError
from comfy_gateway.models import CatalogError, bound_requirement, prepare_models
from comfy_gateway.nodes import install_packs, manifest_classes, packs_for, reload_nodes
from comfy_gateway.output import ExitCode, Item, Reporter
from comfy_gateway.restart import MANUAL, can_restart
from comfy_gateway.sources import Source, SourceError, read
from comfy_gateway.testrun_cmd import test_workflow
from comfy_gateway.workflows import (
    MANIFEST_FILE,
    MAPPING_FILE,
    WORKFLOW_FILE,
    WorkflowFolder,
    list_workflows,
)


@dataclass
class OpenedSource:
    """A Source read for setup, with the Workflow folder and Manifest it lands in."""

    spec: str
    name: str | None
    source: Source
    workflow_id: str
    folder: WorkflowFolder
    manifest: Manifest


BLOCKERS = (
    "SOURCE_ERROR",
    "INVALID_MANIFEST",
    "INVALID_CATALOG",
    "UNKNOWN_NODE",
    "REMOTE",
    "NO_CUSTOM_NODES_DIR",
    "TRUST_ERROR",
    "NEEDS_APPROVAL",
    "UNRESOLVED",
    "CHOOSE",
    "MISSING_SECRET",
    "NO_SPACE",
    "NO_MODELS_DIR",
    "HASH_MISMATCH",
    "CONFIRM",
)
"""Item codes of the check phase that keep a Source from installing."""

MANIFEST_FIXES = ("NEEDS_APPROVAL", "UNRESOLVED", "CHOOSE", "MISSING_SECRET", "CONFIRM")
"""Blockers fixed through the Manifest (a pinned commit, a model URL): a dropped Source keeps it."""

ASKED = ("NEEDS_APPROVAL", "CONFIRM")
"""Blockers the install phase asks about at a terminal, so they do not drop a Source there."""


@dataclass
class _Checked:
    """A Source after the quiet check that precedes installing it."""

    spec: str
    opened: OpenedSource | None
    items: list[Item]
    code: ExitCode
    blockers: list[str]
    manifest: Manifest | None


@dataclass
class _Outcome:
    """One Source's line in the end summary."""

    code: str
    subject: str
    fields: dict[str, str]
    exit_code: ExitCode


@dataclass
class _Pending:
    """A Source whose new Node packs wait for ComfyUI's restart (steps 3-7 come after it)."""

    index: int
    """Its place in the end summary."""
    opened: OpenedSource
    classes: list[str]


@dataclass
class _Run:
    """What installing each Source of one `cg setup` shares."""

    config: Config
    comfy: ComfyClient
    reporter: Reporter
    timeout: float
    yes: bool
    verify_existing: bool
    model_urls: Mapping[str, str] | None
    stdin: TextIO | None
    level: str | None
    """The Test level for every Source (`--test`), or None for each Source's default."""

    def finish(self, opened: OpenedSource, node_defs: dict[str, Any]) -> _Outcome:
        """Steps 3-7 of one Source, as its summary line."""
        level = self.level or default_level(opened.spec)
        code = finish_source(
            opened,
            config=self.config,
            comfy=self.comfy,
            node_defs=node_defs,
            reporter=self.reporter,
            timeout=self.timeout,
            yes=self.yes,
            verify_existing=self.verify_existing,
            model_urls=self.model_urls,
            stdin=self.stdin,
            level=level,
        )
        if code != ExitCode.OK:
            return _failed(opened, code)
        if level == SKIP:
            fields = {"source": opened.spec}
            return _Outcome("INSTALLED_UNTESTED", opened.workflow_id, fields, code)
        return _Outcome("READY", opened.workflow_id, {"dir": opened.folder.path.as_posix()}, code)

    def after_restart(
        self,
        pending: list[_Pending],
        outcomes: list[_Outcome | None],
        *,
        consent: bool,
        force: bool,
    ) -> None:
        """One restart for every Source that installed Node packs, then their steps 3-7.

        Without consent (`--restart`), or when `cg` cannot restart this ComfyUI,
        one `RESTART_NEEDED` line says how to go on and the Sources wait
        (`RESTART_PENDING`): their Test runs, and the steps before them, need the
        restart.
        """
        specs = " ".join(source.opened.spec for source in pending)
        if len(pending) == 1 and pending[0].opened.name:
            specs += f" --name {pending[0].opened.name}"
        restart = _restart_once(
            self.config,
            self.comfy,
            {source.opened.workflow_id: source.classes for source in pending},
            self.reporter,
            consent=consent,
            force=force,
            rerun=f"cg setup {specs}",
        )
        if restart.needed is not None:
            self.reporter.item(restart.needed.code, restart.needed.subject, **restart.needed.fields)
        node_defs = restart.node_defs
        for source in pending:
            if restart.needed is not None:
                fields = {"source": source.opened.spec}
                outcomes[source.index] = _Outcome(
                    "RESTART_PENDING", source.opened.workflow_id, fields, ExitCode.OK
                )
            elif node_defs is None:
                outcomes[source.index] = _failed(source.opened, restart.code)
            elif any(cls not in node_defs for cls in source.classes):
                outcomes[source.index] = _failed(source.opened, ExitCode.ERROR)
            else:
                outcomes[source.index] = self.finish(source.opened, node_defs)
                # It may have downloaded models ComfyUI now lists.
                node_defs = node_definitions(self.comfy, self.reporter) or node_defs


@dataclass(frozen=True)
class _Restart:
    """How the one restart for new Node packs went."""

    code: ExitCode = ExitCode.OK
    node_defs: dict[str, Any] | None = None
    """ComfyUI's node definitions after the restart; None when it did not restart."""
    needed: Item | None = None
    """No restart: the `RESTART_NEEDED` line to print; the Workflows wait for one."""


def _restart_once(
    config: Config,
    comfy: ComfyClient,
    waiting: Mapping[str, list[str]],
    reporter: Reporter,
    *,
    consent: bool,
    force: bool,
    rerun: str | None,
) -> _Restart:
    """One restart of ComfyUI for the Node packs of `waiting` (Workflow -> its new classes).

    Only with consent (`--restart`) and when `cg` can restart this ComfyUI;
    otherwise the `RESTART_NEEDED <url> workflows= method=cg|manual fix=` line it
    returns says how to go on: `method=manual` when the user must restart ComfyUI themselves
    (known up front, or found on trying), then run `rerun` again (or nothing more
    when `rerun` is None); `method=cg` when `rerun --restart` (or `cg restart`) will.
    """
    method = "cg" if can_restart(config, comfy) else MANUAL
    if consent and method != MANUAL:
        classes = sorted({cls for found in waiting.values() for cls in found})
        code, node_defs = reload_nodes(config, comfy, classes, reporter, force=force)
        if code != MANUAL:
            return _Restart(code, node_defs)
        method = MANUAL
    if method == MANUAL:
        fix = "restart ComfyUI yourself" + (f", then {rerun}" if rerun else "")
    else:
        fix = f"{rerun} --restart" if rerun else "cg restart"
    fields = {"workflows": ",".join(waiting), "method": method, "fix": fix}
    return _Restart(needed=Item("RESTART_NEEDED", comfy.url, fields))


def setup_workflow(
    specs: Sequence[str],
    *,
    name: str | None,
    timeout: float,
    reporter: Reporter,
    yes: bool = False,
    verify_existing: bool = False,
    model_urls: Mapping[str, str] | None = None,
    stdin: TextIO | None = None,
    force: bool = False,
    check: bool = False,
    restart: bool = False,
    test_level: str | None = None,
) -> ExitCode:
    """Set up one or several Sources, or with `check` only report their blockers.

    Every Source is checked first (quietly: only a dropped Source's check lines are
    shown); a Source with blockers is dropped, the others install one after another,
    and a failure does not stop the rest. The end summary has one line per Source:
    `READY`, `INSTALLED_UNTESTED`, `RESTART_PENDING`, `FAILED reason=` or
    `DROPPED blockers=`. The exit code is 0 only when every Source is ready,
    installed untested or waits for a restart, else the first failure's code.
    `test_level` is the Test level of every Source; None uses `default_level`.
    """
    config = load_config(reporter)
    if config is None:
        return ExitCode.ERROR
    comfy = require_comfy(config, reporter)
    node_defs = None if comfy is None else node_definitions(comfy, reporter)
    if comfy is None or node_defs is None:
        return ExitCode.COMFY_DOWN
    at_terminal = not check and (stdin or sys.stdin).isatty()
    checked = [
        _check_quietly(
            spec,
            name,
            config=config,
            comfy=comfy,
            node_defs=node_defs,
            reporter=reporter,
            yes=yes,
            verify_existing=verify_existing,
            model_urls=model_urls,
            at_terminal=at_terminal,
            check=check,
        )
        for spec in specs
    ]
    disk = _share_disk(checked, check=check)
    if check:
        return _report_check(checked, disk, reporter)
    run = _Run(
        config, comfy, reporter, timeout, yes, verify_existing, model_urls, stdin, test_level
    )
    outcomes: list[_Outcome | None] = []
    pending: list[_Pending] = []
    installed = 0
    for source in checked:
        if source.opened is None or source.blockers:
            outcomes.append(_drop(source, reporter))
            continue
        for item in source.items:
            if item.code == "SOURCE":
                reporter.item(item.code, item.subject, **item.fields)
        if installed:
            # An earlier Source may have downloaded models ComfyUI now lists.
            fresh = node_definitions(comfy, reporter)
            if fresh is None:
                outcomes.append(_failed(source.opened, ExitCode.COMFY_DOWN))
                continue
            node_defs = fresh
        installed += 1
        code, waiting = install_node_packs(
            source.opened,
            config=config,
            comfy=comfy,
            node_defs=node_defs,
            reporter=reporter,
            stdin=stdin,
        )
        if code != ExitCode.OK:
            outcomes.append(_failed(source.opened, code))
            continue
        if waiting:
            # Steps 3-7 need ComfyUI's definitions of the new classes: after the restart.
            pending.append(_Pending(len(outcomes), source.opened, waiting))
            outcomes.append(None)
            continue
        outcomes.append(run.finish(source.opened, node_defs))
    if pending:
        run.after_restart(pending, outcomes, consent=restart, force=force)
    first = ExitCode.OK
    for outcome in outcomes:
        assert outcome is not None
        reporter.item(outcome.code, outcome.subject, **outcome.fields)
        first = first or outcome.exit_code
    return first


def default_level(spec: str) -> str:
    """The Test level of a Source set up without `--test`.

    `standard` (the Task's reference job) for a Predefined Template, whose run
    time feeds the comparison; `quick` for a Custom Workflow, which only needs
    to prove it runs.
    """
    return "standard" if templates.named_by(spec) else "quick"


def _check_quietly(
    spec: str,
    name: str | None,
    *,
    config: Config,
    comfy: ComfyClient,
    node_defs: dict[str, Any],
    reporter: Reporter,
    yes: bool,
    verify_existing: bool,
    model_urls: Mapping[str, str] | None,
    at_terminal: bool,
    check: bool = False,
) -> _Checked:
    """The check phase with its lines held back: shown only if the Source is dropped.

    The check works on a copy of the Source and its Manifest, so the install phase
    starts afresh and prints its own lines (no line appears twice). With `check`
    (`cg setup --check`) every blocker counts, a pickle model's Approval included.
    """
    held = Reporter(reporter.command, json_summary=False, out=io.StringIO())
    opened = open_source(spec, name, config, held)
    if isinstance(opened, ExitCode):
        return _Checked(spec, None, held.items, opened, ["SOURCE_ERROR"], None)
    trial = replace(
        opened, source=copy.deepcopy(opened.source), manifest=copy.deepcopy(opened.manifest)
    )
    code = check_source(
        trial,
        config=config,
        comfy=comfy,
        node_defs=node_defs,
        reporter=held,
        yes=yes,
        verify_existing=verify_existing,
        model_urls=model_urls,
    )
    found: list[str] = []
    for item in held.items:
        if item.code not in BLOCKERS or item.code in found:
            continue
        if not check and item.code == "NEEDS_APPROVAL" and item.fields.get("reason") == "pickle":
            # Only a download into quarantine can scan it: the install phase does that.
            continue
        if at_terminal and item.code in ASKED:
            continue
        found.append(item.code)
    if code != ExitCode.OK and not found and not any(i.code in BLOCKERS for i in held.items):
        found.append(code.name)
    return _Checked(spec, opened, held.items, code, found, trial.manifest)


def _share_disk(checked: list[_Checked], *, check: bool) -> Item | None:
    """Disk space for the downloads of every Source together, in Source order.

    A Source whose downloads no longer fit after the earlier Sources' gets a
    `NO_SPACE <id> need= free=` blocker (`free` is what the earlier ones leave).
    A model several Sources load is counted once. Sources that will not install
    anyway (dropped; with `check`, out of space on their own) take no space.
    Returns the `DISK total` line for several Sources, when free space is known.
    """
    free: int | None = None
    taken = 0
    total = 0
    counted: set[tuple[str, str]] = set()
    in_total: set[tuple[str, str]] = set()
    for source in checked:
        plan = next((item for item in source.items if item.code == "PLAN"), None)
        if source.opened is None or plan is None:
            continue
        if free is None and "free" in plan.fields:
            free = int(plan.fields["free"])
        files = {
            (item.fields.get("dest", ""), item.subject): int(item.fields.get("size") or 0)
            for item in source.items
            if item.code == "MISSING_MODEL"
        }
        planned = int(plan.fields["bytes"])
        total += planned - sum(size for key, size in files.items() if key in in_total)
        in_total |= files.keys()
        if "NO_SPACE" in source.blockers or (source.blockers and not check):
            continue
        need = planned - sum(size for key, size in files.items() if key in counted)
        if free is not None and taken + need > free:
            subject = source.opened.workflow_id
            source.items.append(
                Item("NO_SPACE", subject, {"need": str(need), "free": str(free - taken)})
            )
            source.blockers.append("NO_SPACE")
            source.code = source.code or ExitCode.ERROR
            continue
        taken += need
        counted |= files.keys()
    if len(checked) < 2 or free is None:
        return None
    return Item(
        "DISK", "total", {"sources": str(len(checked)), "need": str(total), "free": str(free)}
    )


def _report_check(checked: list[_Checked], disk: Item | None, reporter: Reporter) -> ExitCode:
    """`cg setup --check`: every Source's check lines, then one line per Source.

    The `DISK total` line compares all downloads with the free disk. Then
    `BLOCKED <id> blockers=` or `CLEAR <id>`; the exit code is the first blocked
    Source's, 0 when every Source is ready to install.
    """
    first = ExitCode.OK
    for source in checked:
        for item in source.items:
            reporter.item(item.code, item.subject, **item.fields)
    if disk is not None:
        reporter.item(disk.code, disk.subject, **disk.fields)
    for source in checked:
        subject = source.opened.workflow_id if source.opened is not None else source.spec
        if source.blockers:
            reporter.item(
                "BLOCKED", subject, blockers=",".join(source.blockers), source=source.spec
            )
            first = first or source.code or ExitCode.ERROR
        else:
            reporter.item("CLEAR", subject, source=source.spec)
    return first


def _drop(source: _Checked, reporter: Reporter) -> _Outcome:
    """Show a dropped Source's check lines and save its Manifest.

    The Manifest is where the fixes go: `cg approve` finds the pinned Node pack
    commits there, and a model's URL can be written into it before setting up again.
    """
    for item in source.items:
        reporter.item(item.code, item.subject, **item.fields)
    subject = source.spec
    if source.opened is not None:
        subject = source.opened.workflow_id
        if source.manifest is not None and (
            source.manifest.node_packs or set(source.blockers) & set(MANIFEST_FIXES)
        ):
            source.opened.folder.path.mkdir(parents=True, exist_ok=True)
            source.manifest.save(source.opened.folder.path / MANIFEST_FILE)
    fields = {"blockers": ",".join(source.blockers), "source": source.spec}
    return _Outcome("DROPPED", subject, fields, source.code or ExitCode.ERROR)


def _failed(opened: OpenedSource, code: ExitCode) -> _Outcome:
    fields = {"reason": code.name.lower(), "exit": str(int(code)), "source": opened.spec}
    return _Outcome("FAILED", opened.workflow_id, fields, code)


def open_source(
    spec: str, name: str | None, config: Config, reporter: Reporter
) -> OpenedSource | ExitCode:
    """Step 1: read the Source and the Manifest of the Workflow it becomes."""
    try:
        source = read(spec, config)
    except SourceError as error:
        reporter.item("SOURCE_ERROR", spec, detail=str(error))
        return ExitCode.ERROR
    workflow_id = name or source.name
    reporter.item(
        "SOURCE",
        spec,
        origin=source.origin,
        container=source.container,
        format=source.format,
        workflow=workflow_id,
    )
    folder = WorkflowFolder(config.workflows_dir / workflow_id)
    try:
        manifest = Manifest.load(folder.path / MANIFEST_FILE)
    except ManifestError as error:
        reporter.item("INVALID_MANIFEST", workflow_id, detail=str(error))
        return ExitCode.ERROR
    manifest.set_source(spec, source.version)
    return OpenedSource(spec, name, source, workflow_id, folder, manifest)


def check_source(
    opened: OpenedSource,
    *,
    config: Config,
    comfy: ComfyClient,
    node_defs: dict[str, Any],
    reporter: Reporter,
    yes: bool = False,
    verify_existing: bool = False,
    model_urls: Mapping[str, str] | None = None,
) -> ExitCode:
    """The check phase: report every blocker of a Source, change nothing.

    Nothing is asked, downloaded or installed and no Workflow folder is written.
    Blockers are those of exit codes 1 (unknown node classes, unresolved models),
    4 (missing secrets), 5 (Approvals) and 9 (downloads awaiting confirmation);
    the code returned is the one setup would stop at first (Node packs, then
    models: secret, Approval, error, confirmation). Node classes whose
    packs are not installed yet get stand-in definitions, so the models of the
    nodes ComfyUI does know are still checked.
    """
    first = ExitCode.OK
    missing = sorted(opened.source.node_classes - set(node_defs))
    if missing:
        for cls in missing:
            reporter.item("MISSING_NODE", cls, workflow=opened.workflow_id)
        packs = packs_for(config, opened.workflow_id, missing, opened.manifest, reporter)
        install_packs(config, comfy, packs, reporter, check=True)
        first = packs.code
        node_defs = {**{cls: {"input": {}} for cls in missing}, **node_defs}
    try:
        graph = opened.source.to_api(node_defs)
    except SourceError as error:
        reporter.item("SOURCE_ERROR", opened.spec, detail=str(error))
        return first or ExitCode.ERROR
    _record_model_links(opened, model_urls, reporter)
    prepared = _prepare_models(
        opened,
        config=config,
        comfy=comfy,
        graph=graph,
        node_defs=node_defs,
        reporter=reporter,
        yes=yes,
        verify_existing=verify_existing,
        stdin=None,
        check=True,
    )
    return first or prepared.code


def install_node_packs(
    opened: OpenedSource,
    *,
    config: Config,
    comfy: ComfyClient,
    node_defs: dict[str, Any],
    reporter: Reporter,
    stdin: TextIO | None = None,
) -> tuple[ExitCode, list[str]]:
    """Step 2: install the Node packs of the classes ComfyUI does not know.

    Returns the code and those classes: ComfyUI loads them only after a restart,
    which the caller does once for every Source (`--restart`).
    """
    missing = sorted(opened.source.node_classes - set(node_defs))
    if not missing:
        return ExitCode.OK, []
    for cls in missing:
        reporter.item("MISSING_NODE", cls, workflow=opened.workflow_id)
    packs = packs_for(config, opened.workflow_id, missing, opened.manifest, reporter)
    install_packs(config, comfy, packs, reporter, stdin)
    if packs.entries:
        # Recorded before stopping, so `cg approve` finds the pinned commit.
        opened.folder.path.mkdir(parents=True, exist_ok=True)
        opened.manifest.save(opened.folder.path / MANIFEST_FILE)
    return packs.code, missing


def finish_source(
    opened: OpenedSource,
    *,
    config: Config,
    comfy: ComfyClient,
    node_defs: dict[str, Any],
    reporter: Reporter,
    timeout: float,
    yes: bool = False,
    verify_existing: bool = False,
    model_urls: Mapping[str, str] | None = None,
    stdin: TextIO | None = None,
    level: str | None = None,
) -> ExitCode:
    """Steps 3-7 of the install phase, stopping at the first blocker.

    `node_defs` must know every class of the Source (after step 2's restart).
    The Test run is at `level` (`skip` marks the Workflow untested instead).
    """
    source, workflow_id, folder, manifest = (
        opened.source,
        opened.workflow_id,
        opened.folder,
        opened.manifest,
    )

    # 3. API format
    try:
        graph = source.to_api(node_defs)
    except SourceError as error:
        reporter.item("SOURCE_ERROR", opened.spec, detail=str(error))
        return ExitCode.ERROR

    # 4. Models: the Source's own links go into the Manifest.
    _record_model_links(opened, model_urls, reporter)
    prepared = _prepare_models(
        opened,
        config=config,
        comfy=comfy,
        graph=graph,
        node_defs=node_defs,
        reporter=reporter,
        yes=yes,
        verify_existing=verify_existing,
        stdin=stdin,
    )
    if prepared.code == ExitCode.COMFY_DOWN:
        return prepared.code
    if prepared.catalog_error:
        return ExitCode.ERROR
    node_defs = prepared.node_defs

    # 5. Mapping (merged with the user's edits), then the Workflow folder
    if source.mapping is not None:
        # A curated Template's hand-written Mapping stands in for the generated one.
        try:
            loaded = mapping.Mapping.from_dict({**source.mapping, "id": workflow_id})
        except MappingError as error:
            reporter.item("INVALID_MAPPING", workflow_id, detail=str(error))
            return ExitCode.VALIDATION_FAILED
    else:
        loaded = mapping.generate(workflow_id, graph, node_defs)
    if (folder.path / MAPPING_FILE).exists():
        try:
            existing = folder.mapping()
        except MappingError as error:
            reporter.item("INVALID_MAPPING", workflow_id, detail=str(error))
            return ExitCode.VALIDATION_FAILED
        merged = mapping.merge(existing, loaded, graph)
        for conflict in merged.conflicts:
            reporter.item(conflict.code, workflow_id, **conflict.fields())
        loaded = merged.mapping
    folder.path.mkdir(parents=True, exist_ok=True)
    write_json(folder.path / WORKFLOW_FILE, graph)
    manifest.save(folder.path / MANIFEST_FILE)
    folder.save_mapping(loaded)
    reporter.item("WROTE", folder.path.as_posix(), params=",".join(loaded.params))
    _copy_fixtures(source.fixtures, config.fixtures_dir / workflow_id, reporter)
    if prepared.code != ExitCode.OK:
        return prepared.code

    # 6. Validate
    problems = mapping.validate(graph, loaded, node_defs)
    for problem in problems:
        reporter.item(problem.code, workflow_id, **problem.fields())
    if problems:
        reporter.item("INVALID", workflow_id, problems=str(len(problems)))
        return ExitCode.VALIDATION_FAILED

    # 7. Test run (`READY` is the caller's summary line)
    return test_workflow(workflow_id, timeout=timeout, reporter=reporter, level=level)


def _record_model_links(
    opened: OpenedSource, model_urls: Mapping[str, str] | None, reporter: Reporter
) -> None:
    """The Source's own model links and the `--model` URLs, into the Manifest."""
    for link in opened.source.model_links:
        fields = {"dest": link.directory, "url": link.url}
        if link.sha256:
            fields["sha256"] = link.sha256
        reporter.item("MODEL_LINK", link.filename, **fields)
        opened.manifest.add_model_link(link)
    for filename, url in (model_urls or {}).items():
        entry = opened.manifest.model(filename)
        if entry.get("url") != url:
            # Another file: the old one's size, hash and Approval do not describe it.
            for key in ("size", "sha256", "approval"):
                entry.pop(key, None)
        entry["url"] = url


@dataclass
class _Models:
    code: ExitCode
    node_defs: dict[str, Any]
    catalog_error: bool = False


def _prepare_models(
    opened: OpenedSource,
    *,
    config: Config,
    comfy: ComfyClient,
    graph: dict[str, Any],
    node_defs: dict[str, Any],
    reporter: Reporter,
    yes: bool,
    verify_existing: bool,
    stdin: TextIO | None,
    check: bool = False,
) -> _Models:
    confirm = f"cg setup {opened.spec}" + (f" --name {opened.name}" if opened.name else "")
    try:
        prepared = prepare_models(
            config=config,
            comfy=comfy,
            workflow_id=opened.workflow_id,
            graph=graph,
            node_defs=node_defs,
            manifest=opened.manifest,
            reporter=reporter,
            yes=yes,
            verify_existing=verify_existing,
            confirm=f"{confirm} --yes",
            stdin=stdin,
            check=check,
        )
    except CatalogError as error:
        reporter.item("INVALID_CATALOG", "catalog.json", detail=str(error))
        return _Models(ExitCode.ERROR, node_defs, catalog_error=True)
    return _Models(prepared.code, prepared.node_defs)


def setup_from_manifest(
    workflow: str | None,
    *,
    reporter: Reporter,
    yes: bool = False,
    verify_existing: bool = False,
    stdin: TextIO | None = None,
    force: bool = False,
    restart: bool = False,
) -> ExitCode:
    """Recreate the Node packs and models of one or every Workflow from its Manifest.

    ComfyUI restarts once for the new Node packs only with `restart` (`--restart`);
    otherwise, or when `cg` cannot restart it, `RESTART_NEEDED` closes the output.
    """
    config = load_config(reporter)
    if config is None:
        return ExitCode.ERROR
    comfy = require_comfy(config, reporter)
    node_defs = None if comfy is None else node_definitions(comfy, reporter)
    if comfy is None or node_defs is None:
        return ExitCode.COMFY_DOWN
    folders = list_workflows(config.workflows_dir)
    if workflow is not None:
        folders = [f for f in folders if f.id == workflow]
        if not folders:
            reporter.item("UNKNOWN_WORKFLOW", workflow)
            return ExitCode.ERROR
    code, waiting = _recreate_node_packs(config, comfy, folders, node_defs, reporter, stdin=stdin)
    if code != ExitCode.OK:
        return code
    needed = None
    if waiting:
        restarted = _restart_once(
            config, comfy, waiting, reporter, consent=restart, force=force, rerun=None
        )
        needed = restarted.needed
        if needed is None:
            if restarted.code != ExitCode.OK or restarted.node_defs is None:
                return restarted.code
            node_defs = restarted.node_defs
    worst = ExitCode.OK
    for folder in folders:
        try:
            graph = folder.graph()
            manifest = Manifest.load(folder.path / MANIFEST_FILE)
        except (MappingError, ManifestError) as error:
            reporter.item("INVALID_WORKFLOW", folder.id, detail=str(error))
            worst = worst or ExitCode.ERROR
            continue
        requirements = [
            bound_requirement(entry["filename"], binds, graph, node_defs)
            for entry in manifest.models
            if (binds := [str(b) for b in cast(list[Any], entry.get("binds") or [])])
        ]
        confirm = f"cg setup --from-manifest {folder.id} --yes"
        try:
            prepared = prepare_models(
                config=config,
                comfy=comfy,
                workflow_id=folder.id,
                graph=graph,
                node_defs=node_defs,
                manifest=manifest,
                reporter=reporter,
                yes=yes,
                verify_existing=verify_existing,
                confirm=confirm,
                requirements=requirements,
                stdin=stdin,
            )
        except CatalogError as error:
            reporter.item("INVALID_CATALOG", "catalog.json", detail=str(error))
            return ExitCode.ERROR
        node_defs = prepared.node_defs
        write_json(folder.path / WORKFLOW_FILE, graph)
        manifest.save(folder.path / MANIFEST_FILE)
        if prepared.code != ExitCode.OK:
            worst = worst or prepared.code
            continue
        reporter.item("RECREATED", folder.id, models=str(len(requirements)))
    if needed is not None:
        reporter.item(needed.code, needed.subject, **needed.fields)
    return worst


def _recreate_node_packs(
    config: Config,
    comfy: ComfyClient,
    folders: list[WorkflowFolder],
    node_defs: dict[str, Any],
    reporter: Reporter,
    *,
    stdin: TextIO | None,
) -> tuple[ExitCode, dict[str, list[str]]]:
    """Install the Manifests' Node packs ComfyUI lacks (Approvals that still match are reused).

    Returns the code and, per Workflow, the classes ComfyUI loads only after a restart.
    """
    waiting: dict[str, list[str]] = {}
    worst = ExitCode.OK
    for folder in folders:
        path = folder.path / MANIFEST_FILE
        try:
            manifest = Manifest.load(path)
        except ManifestError:
            continue  # reported with the models below
        missing = sorted(manifest_classes(manifest) - set(node_defs))
        if not missing:
            continue
        for cls in missing:
            reporter.item("MISSING_NODE", cls, workflow=folder.id)
        packs = packs_for(config, folder.id, missing, manifest, reporter)
        install_packs(config, comfy, packs, reporter, stdin)
        manifest.save(path)
        if packs.restart:
            waiting[folder.id] = missing
        worst = worst or packs.code
    return worst, waiting


def _copy_fixtures(fixtures: tuple[Path, ...], dest: Path, reporter: Reporter) -> None:
    """A curated Template's reference inputs into `fixtures/<workflow>/`; the user's copies win."""
    for fixture in fixtures:
        target = dest / fixture.name
        if not target.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixture, target)
        reporter.item("FIXTURE", target.as_posix())
