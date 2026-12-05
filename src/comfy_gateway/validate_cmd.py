"""`cg validate`: check Workflows' Mappings against the running ComfyUI.

Items: one `<PROBLEM_CODE> <workflow> param=... bind=... detail=...` line per
problem, then `INVALID <workflow> problems=<n>` or `OK <workflow>`.
`INVALID_MAPPING` when a Mapping or graph cannot be read, `NOT_FOUND` for an
unknown name, `COMFY_DOWN` when node definitions cannot be fetched.
"""

from __future__ import annotations

from collections.abc import Sequence

from comfy_gateway import mapping
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.mapping import MappingError
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.workflows import WorkflowFolder, list_workflows


def validate_workflows(names: Sequence[str], *, reporter: Reporter) -> ExitCode:
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR

    folders = list_workflows(config.workflows_dir)
    if names:
        by_id = {f.id: f for f in folders}
        missing = [n for n in names if n not in by_id]
        for name in missing:
            reporter.item("NOT_FOUND", name, detail=f"no Workflow folder {name}")
        if missing:
            return ExitCode.ERROR
        folders = [by_id[n] for n in names]
    if not folders:
        reporter.item("NO_WORKFLOWS", str(config.workflows_dir))
        return ExitCode.OK

    if not config.comfy_url:
        reporter.item("COMFY_DOWN", "-", detail="COMFY_URL is not set; run `cg doctor`")
        return ExitCode.COMFY_DOWN
    try:
        node_defs = ComfyClient(config.comfy_url).object_info()
    except ComfyUnavailable as error:
        reporter.item("COMFY_DOWN", config.comfy_url, detail=str(error))
        return ExitCode.COMFY_DOWN

    failed = False
    for folder in folders:
        failed = not _validate_one(folder, node_defs, reporter) or failed
    return ExitCode.VALIDATION_FAILED if failed else ExitCode.OK


def _validate_one(folder: WorkflowFolder, node_defs: dict[str, object], reporter: Reporter) -> bool:
    try:
        graph = folder.graph()
        loaded = folder.mapping()
    except MappingError as error:
        reporter.item("INVALID_MAPPING", folder.id, detail=str(error))
        return False
    problems = mapping.validate(graph, loaded, node_defs)
    for problem in problems:
        reporter.item(problem.code, folder.id, **problem.fields())
    if problems:
        reporter.item("INVALID", folder.id, problems=str(len(problems)))
        return False
    reporter.item("OK", folder.id)
    return True
