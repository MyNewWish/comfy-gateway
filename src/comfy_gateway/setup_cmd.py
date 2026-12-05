"""`cg setup <source>`: turn a Source into a Workflow folder and prove it with a Test run.

The pipeline, one step after another (later tickets slot in where marked):

1. read the Source (file, `template:<name>` or URL; JSON, PNG or WebP);
2. node classes ComfyUI does not know -> `MISSING_NODE` (Node pack resolution,
   Trust reports, install and restart plug in here);
3. convert to API format with ComfyUI's node definitions;
4. models (resolution, downloads and filename rewrites plug in here; for now
   the Source's embedded model links go into the Manifest);
5. write `workflows/<id>/` (workflow.json, manifest.json) and generate the
   Mapping, merging with an existing one so user edits survive (`CONFLICT` lines);
6. validate the Mapping against the node definitions;
7. a Test run (`cg test`), then `READY <id> dir=<folder>`.

Exit codes: 1 unreadable Source or missing node classes, 6 invalid Mapping,
7 ComfyUI down, 8 failed Test run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from comfy_gateway import mapping
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.manifest import Manifest, ManifestError
from comfy_gateway.mapping import MappingError
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.sources import SourceError, read
from comfy_gateway.testrun_cmd import test_workflow
from comfy_gateway.workflows import MANIFEST_FILE, MAPPING_FILE, WORKFLOW_FILE, WorkflowFolder


def setup_workflow(spec: str, *, name: str | None, timeout: float, reporter: Reporter) -> ExitCode:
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

    # 2. Node classes
    missing = sorted(source.node_classes - set(node_defs))
    if missing:
        for cls in missing:
            reporter.item("MISSING_NODE", cls, workflow=workflow_id)
        return ExitCode.ERROR

    # 3. API format
    try:
        graph = source.to_api(node_defs)
    except SourceError as error:
        reporter.item("SOURCE_ERROR", spec, detail=str(error))
        return ExitCode.ERROR

    # 4. Models: the Source's own links go into the Manifest.
    folder = WorkflowFolder(config.workflows_dir / workflow_id)
    try:
        manifest = Manifest.load(folder.path / MANIFEST_FILE)
    except ManifestError as error:
        reporter.item("INVALID_MANIFEST", workflow_id, detail=str(error))
        return ExitCode.ERROR
    manifest.set_source(spec)
    for link in source.model_links:
        fields = {"dest": link.directory, "url": link.url}
        if link.sha256:
            fields["sha256"] = link.sha256
        reporter.item("MODEL_LINK", link.filename, **fields)
        manifest.add_model_link(link)

    # 5. Mapping (merged with the user's edits), then the Workflow folder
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


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
