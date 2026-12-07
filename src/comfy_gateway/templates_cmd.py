"""`cg templates [--task <task>] [--all]`: the inventory of Predefined Templates,
then the custom section (see `custom_workflows.list_custom`).

One line per Template in the predefined section::

    TEMPLATE <name> section=predefined tasks= label= pick_if= version= kind= source= title=
        description= state=installed|partial|not_installed|unknown [remaining=<bytes>]
        size=<bytes>|unknown need_gb=|unknown [gpu_gb=] rating=ok|tight|insufficient|unknown
        [note="slower, offloads"] requires=none|HF_TOKEN [licence=<url>]
        [installed_version=<version>|unknown [update_available=yes]] time=<seconds>|not_measured

A Template whose `template.json` does not fit its schema is reported as
`INVALID_TEMPLATE <name> detail=` instead, and the exit code is 1.

The model fields, from `state` to `licence`, are those of `comfy_gateway.model_fit`,
on predefined and custom rows alike: a Template is `installed` when a Workflow set
up from it is in the Project with all its models on disk. The VRAM rating uses
Catalog sizes, or the Manifest's `min_vram_gb` (before setup, the one the Template's
`template.json` seeds): rows rated `insufficient` (custom
ones too) are hidden unless `--all`; without a detected GPU the rating is
`unknown` and nothing is hidden.

An installed Template shows the `version` its Workflow was set up from (recorded
in the Manifest's `source`), and `update_available=yes` when the shipped
`version` is newer. Updating is re-running `cg setup template:<name>`, which
merges the Mapping and keeps the user's edits. Custom Workflows are never flagged.

`time` is the median seconds of this machine's runs of the installed Workflow at
its Task's reference job (`comfy_gateway.timing`), on predefined and custom rows
alike; `not_measured` when there is none, or the Template is not set up.

ComfyUI is not needed: the models are read from each installed Workflow's
Manifest, else from the Template's graph and the Catalog, and looked up in
`COMFY_ROOT/models` when ComfyUI does not answer.
"""

from __future__ import annotations

from typing import Any, cast

from comfy_gateway import templates
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.custom_workflows import list_custom
from comfy_gateway.manifest import Manifest
from comfy_gateway.model_fit import Machine, RowModel, fit, manifest_models
from comfy_gateway.models.catalog import Catalog, CatalogError
from comfy_gateway.models.resolve import LOADER_FOLDERS, MODEL_EXTENSIONS
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.templates import PredefinedTemplate, predefined
from comfy_gateway.timing import NOT_MEASURED, RunTimes
from comfy_gateway.trust import manifests
from comfy_gateway.workflows import MAPPING_FILE, WorkflowFolder


def list_templates(task: str | None, *, show_all: bool, reporter: Reporter) -> ExitCode:
    try:
        config: Config | None = Config.load()
    except ConfigError:
        config = None  # Still list the Templates; what is installed is unknown.
    try:
        catalog = Catalog.load(config) if config else Catalog.bundled()
    except CatalogError as error:
        reporter.item("INVALID_CATALOG", "catalog.json", detail=str(error))
        return ExitCode.ERROR
    installed: dict[str, tuple[Manifest, WorkflowFolder]] = {}
    if config is not None:
        for item in manifests(config):
            template = templates.named_by(item.manifest.source_spec)
            if template is not None and (item.path.parent / MAPPING_FILE).is_file():
                installed.setdefault(
                    template.name, (item.manifest, WorkflowFolder(item.path.parent))
                )
    machine = Machine.probe(config)
    times = RunTimes(config)
    code = ExitCode.OK
    for template in predefined():
        try:
            template.check()
        except templates.TemplateError as error:
            reporter.item("INVALID_TEMPLATE", template.name, detail=str(error))
            code = ExitCode.ERROR
            continue
        if task is not None and task not in template.tasks:
            continue
        manifest, workflow = installed.get(template.name, (None, None))
        models = manifest_models(manifest) if manifest else _graph_models(template, catalog)
        seeded = manifest or Manifest(dict(template.manifest_seed))
        row = fit(models, manifest=seeded, installed=manifest is not None, machine=machine)
        if row.insufficient and not show_all:
            continue
        fields = {
            "section": "predefined",
            "tasks": ",".join(template.tasks),
            "label": template.label,
            "pick_if": template.pick_if,
            "version": template.version,
            "kind": template.kind,
            "source": template.spec,
            "title": template.title,
            "description": template.description,
            **row.fields,
        }
        if manifest is not None:
            fields.update(_update(manifest.source_version, template.version))
        fields["time"] = times.time(workflow) if workflow else NOT_MEASURED
        reporter.item("TEMPLATE", template.name, **fields)
    list_custom(task, reporter, show_all=show_all, machine=machine, times=times)
    return code


def _update(installed: str | None, shipped: str) -> dict[str, str]:
    """`update_available` when the shipped version is newer than the one set up.

    A Workflow set up before versions were recorded is never flagged: its version is unknown.
    """
    if installed is None:
        return {"installed_version": "unknown"}
    fields = {"installed_version": installed}
    if shipped and _version_key(shipped) > _version_key(installed):
        fields["update_available"] = "yes"
    return fields


def _version_key(version: str) -> tuple[int, ...]:
    """Dotted numbers compare numerically (`10` is newer than `9`); other text sorts lowest."""
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return ()


def _graph_models(template: PredefinedTemplate, catalog: Catalog) -> list[RowModel]:
    """The model files the Template's graph loads, placed and sized by the Catalog."""
    models: dict[str, RowModel] = {}
    for raw in template.workflow.values():
        if not isinstance(raw, dict):
            continue
        node = cast(dict[str, Any], raw)
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, value in cast(dict[str, Any], inputs).items():
            if not isinstance(value, str) or not value.lower().endswith(MODEL_EXTENSIONS):
                continue
            entry = catalog.find(value)
            if entry is not None:
                models.setdefault(value, RowModel(value, entry.dest, entry.size, entry.gated))
            else:
                dest = LOADER_FOLDERS.get(f"{node.get('class_type')}.{key}")
                models.setdefault(value, RowModel(value, dest, None, None))
    return list(models.values())
