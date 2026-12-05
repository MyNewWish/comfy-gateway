"""`cg setup <source>`: turn a Source into a Workflow folder and prove it with a Test run.

The pipeline, one step after another (later tickets slot in where marked):

1. read the Source (file, `template:<name>` or URL; JSON, PNG or WebP);
2. node classes ComfyUI does not know -> `MISSING_NODE`, then (`comfy_gateway.nodes`)
   their Node packs from ComfyUI-Manager's node database, a Trust report and the
   user's Approval for each (the Manifest entry is written before stopping with
   `NEEDS_APPROVAL`), install from the pinned zip, and a restart of ComfyUI
   (refused while prompts are queued unless `--force`);
3. convert to API format with ComfyUI's node definitions;
4. models (`models.prepare_models`): match loader options, resolve URLs
   (workflow links -> Catalog -> Hugging Face search), plan, download with
   confirmation (`--yes`), rewrite file names in the graph, record the Manifest;
   a blocked models step still writes the Workflow folder (so a URL can be put
   in its Manifest) and stops before validation;
5. write `workflows/<id>/` (workflow.json, manifest.json) and generate the
   Mapping, merging with an existing one so user edits survive (`CONFLICT` lines);
6. validate the Mapping against the node definitions;
7. a Test run (`cg test`), then `READY <id> dir=<folder>`.

`cg setup --from-manifest [id]` recreates the Node packs and models of existing
Workflows (all, or one) from their Manifests on this ComfyUI: install the packs
whose classes ComfyUI lacks (reusing Approvals that still match the pinned
commit; one restart for all), download what is missing, verify hashes, rewrite
file names to what this ComfyUI lists.

Exit codes: 1 unreadable Source, unknown node classes, failed pack install,
unresolved model or failed download, 4 missing secret (gated model), 5 a Node
pack or pickle model needs Approval, 6 invalid Mapping, 7 ComfyUI down, 8 failed
Test run, 9 downloads await confirmation, 10 ComfyUI busy (restart refused).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO, cast

from comfy_gateway import mapping
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.manifest import Manifest, ManifestError
from comfy_gateway.mapping import MappingError
from comfy_gateway.models import CatalogError, bound_requirement, prepare_models
from comfy_gateway.nodes import install_packs, manifest_classes, packs_for, reload_nodes
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.sources import SourceError, read
from comfy_gateway.testrun_cmd import test_workflow
from comfy_gateway.workflows import (
    MANIFEST_FILE,
    MAPPING_FILE,
    WORKFLOW_FILE,
    WorkflowFolder,
    list_workflows,
)


def setup_workflow(
    spec: str,
    *,
    name: str | None,
    timeout: float,
    reporter: Reporter,
    yes: bool = False,
    verify_existing: bool = False,
    model_urls: Mapping[str, str] | None = None,
    stdin: TextIO | None = None,
    force: bool = False,
) -> ExitCode:
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    if not config.comfy_url:
        reporter.item("COMFY_DOWN", "-", detail="COMFY_URL is not set; run `cg doctor`")
        return ExitCode.COMFY_DOWN
    comfy = ComfyClient(config.comfy_url)
    try:
        node_defs = comfy.object_info()
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", config.comfy_url, detail=str(error))
        return ExitCode.COMFY_DOWN

    # 1. Source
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
    manifest.set_source(spec)

    # 2. Node classes: their packs, Approval, install, restart
    missing = sorted(source.node_classes - set(node_defs))
    if missing:
        for cls in missing:
            reporter.item("MISSING_NODE", cls, workflow=workflow_id)
        packs = packs_for(config, workflow_id, missing, manifest, reporter)
        install_packs(config, comfy, packs, reporter, stdin)
        if packs.entries:
            # Recorded before stopping, so `cg approve` finds the pinned commit.
            folder.path.mkdir(parents=True, exist_ok=True)
            manifest.save(folder.path / MANIFEST_FILE)
        if packs.code != ExitCode.OK:
            return packs.code
        code, reloaded = reload_nodes(config, comfy, missing, reporter, force=force)
        if reloaded is None or code != ExitCode.OK:
            return code
        node_defs = reloaded

    # 3. API format
    try:
        graph = source.to_api(node_defs)
    except SourceError as error:
        reporter.item("SOURCE_ERROR", spec, detail=str(error))
        return ExitCode.ERROR

    # 4. Models: the Source's own links go into the Manifest.
    for link in source.model_links:
        fields = {"dest": link.directory, "url": link.url}
        if link.sha256:
            fields["sha256"] = link.sha256
        reporter.item("MODEL_LINK", link.filename, **fields)
        manifest.add_model_link(link)
    for filename, url in (model_urls or {}).items():
        entry = manifest.model(filename)
        if entry.get("url") != url:
            # Another file: the old one's size, hash and Approval do not describe it.
            for key in ("size", "sha256", "approval"):
                entry.pop(key, None)
        entry["url"] = url
    confirm = f"cg setup {spec}" + (f" --name {name}" if name else "") + " --yes"
    try:
        prepared = prepare_models(
            config=config,
            comfy=comfy,
            workflow_id=workflow_id,
            graph=graph,
            node_defs=node_defs,
            manifest=manifest,
            reporter=reporter,
            yes=yes,
            verify_existing=verify_existing,
            confirm=confirm,
            stdin=stdin,
        )
    except CatalogError as error:
        reporter.item("INVALID_CATALOG", "catalog.json", detail=str(error))
        return ExitCode.ERROR
    if prepared.code == ExitCode.COMFY_DOWN:
        return prepared.code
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
    _write_json(folder.path / WORKFLOW_FILE, graph)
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

    # 7. Test run
    code = test_workflow(workflow_id, timeout=timeout, reporter=reporter)
    if code == ExitCode.OK:
        reporter.item("READY", workflow_id, dir=folder.path.as_posix())
    return code


def setup_from_manifest(
    workflow: str | None,
    *,
    reporter: Reporter,
    yes: bool = False,
    verify_existing: bool = False,
    stdin: TextIO | None = None,
    force: bool = False,
) -> ExitCode:
    """Recreate the Node packs and models of one or every Workflow from its Manifest."""
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    if not config.comfy_url:
        reporter.item("COMFY_DOWN", "-", detail="COMFY_URL is not set; run `cg doctor`")
        return ExitCode.COMFY_DOWN
    comfy = ComfyClient(config.comfy_url)
    try:
        node_defs = comfy.object_info()
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", config.comfy_url, detail=str(error))
        return ExitCode.COMFY_DOWN
    folders = list_workflows(config.workflows_dir)
    if workflow is not None:
        folders = [f for f in folders if f.id == workflow]
        if not folders:
            reporter.item("UNKNOWN_WORKFLOW", workflow)
            return ExitCode.ERROR
    code, node_defs = _recreate_node_packs(
        config, comfy, folders, node_defs, reporter, stdin=stdin, force=force
    )
    if code != ExitCode.OK:
        return code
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
        _write_json(folder.path / WORKFLOW_FILE, graph)
        manifest.save(folder.path / MANIFEST_FILE)
        if prepared.code != ExitCode.OK:
            worst = worst or prepared.code
            continue
        reporter.item("RECREATED", folder.id, models=str(len(requirements)))
    return worst


def _recreate_node_packs(
    config: Config,
    comfy: ComfyClient,
    folders: list[WorkflowFolder],
    node_defs: dict[str, Any],
    reporter: Reporter,
    *,
    stdin: TextIO | None,
    force: bool,
) -> tuple[ExitCode, dict[str, Any]]:
    """Install the Manifests' Node packs ComfyUI lacks (Approvals that still match are reused).

    ComfyUI restarts once, after every Workflow's packs are in place.
    """
    needed: set[str] = set()
    restart = False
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
        restart = restart or packs.restart
        needed.update(missing)
        worst = worst or packs.code
    if worst != ExitCode.OK or not restart:
        return worst, node_defs
    code, reloaded = reload_nodes(config, comfy, sorted(needed), reporter, force=force)
    return code, reloaded if reloaded is not None else node_defs


def _copy_fixtures(fixtures: tuple[Path, ...], dest: Path, reporter: Reporter) -> None:
    """A curated Template's reference inputs into `fixtures/<workflow>/`; the user's copies win."""
    for fixture in fixtures:
        target = dest / fixture.name
        if not target.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixture, target)
        reporter.item("FIXTURE", target.as_posix())


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
