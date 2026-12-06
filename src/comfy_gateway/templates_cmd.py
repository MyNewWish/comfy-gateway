"""`cg templates [--task <task>] [--all]`: the inventory of Predefined Templates,
then the custom section (see `custom_workflows.list_custom`).

One line per Template in the predefined section::

    TEMPLATE <name> section=predefined tasks= label= pick_if= version= kind= source= title=
        description= state=installed|partial|not_installed|unknown [remaining=<bytes>]
        size=<bytes>|unknown need_gb=|unknown [gpu_gb=] rating=ok|tight|insufficient|unknown
        [note="slower, offloads"] requires=none|HF_TOKEN [licence=<url>]
        [installed_version=<version>|unknown [update_available=yes]] time=<seconds>|not_measured

`state` is `installed` when a Workflow set up from the Template is in the Project
and all its models are on disk, `partial` (with the bytes still to download) when
some of that is there, `unknown` when the models folders cannot be found (no
Project, no `COMFY_ROOT`, or a remote ComfyUI). `size` is the whole download.
The VRAM rating is the one `cg setup` prints (Catalog sizes, or the Manifest's
`min_vram_gb`): rows rated `insufficient` are hidden unless `--all`; without a
detected GPU the rating is `unknown` and nothing is hidden.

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

from dataclasses import dataclass
from typing import Any, cast

from comfy_gateway import host
from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.custom_workflows import list_custom
from comfy_gateway.manifest import Manifest
from comfy_gateway.models.catalog import Catalog, CatalogError
from comfy_gateway.models.prepare import ModelFolders
from comfy_gateway.models.resolve import LOADER_FOLDERS, MODEL_EXTENSIONS
from comfy_gateway.models.vram import min_vram_gb, vram_fit
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.sources.read import TEMPLATE_PREFIX
from comfy_gateway.templates import CuratedTemplate, curated
from comfy_gateway.timing import NOT_MEASURED, RunTimes
from comfy_gateway.trust import manifests
from comfy_gateway.values import as_int, as_str
from comfy_gateway.workflows import MAPPING_FILE, WorkflowFolder

TIGHT_NOTE = "slower, offloads"


@dataclass(frozen=True)
class _Model:
    filename: str
    dest: str | None
    size: int | None
    gated: str | None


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
    folders = None
    installed: dict[str, tuple[Manifest, WorkflowFolder]] = {}
    if config is not None:
        folders = ModelFolders(config, ComfyClient(config.comfy_url) if config.comfy_url else None)
        for item in manifests(config):
            source: Any = item.manifest.data.get("source")
            spec = (
                as_str(cast(dict[str, Any], source).get("spec"))
                if isinstance(source, dict)
                else None
            )
            if (
                spec
                and spec.startswith(TEMPLATE_PREFIX)
                and (item.path.parent / MAPPING_FILE).is_file()
            ):
                installed.setdefault(
                    spec[len(TEMPLATE_PREFIX) :],
                    (item.manifest, WorkflowFolder(item.path.parent)),
                )
    gpus = host.probe_gpus()
    times = RunTimes(config)
    for template in curated():
        if task is not None and task not in template.tasks:
            continue
        manifest, workflow = installed.get(template.name, (None, None))
        models = _manifest_models(manifest) if manifest else _graph_models(template, catalog)
        sizes = [m.size for m in models]
        size = sum(s for s in sizes if s is not None)
        fit = vram_fit(size, min_vram_gb(manifest) if manifest else None, gpus)
        if fit is not None and fit.rating == "insufficient" and not show_all:
            continue
        fields = {
            "section": "predefined",
            "tasks": ",".join(template.tasks),
            "label": template.label,
            "pick_if": template.pick_if,
            "version": template.version,
            "kind": template.kind,
            "source": f"{TEMPLATE_PREFIX}{template.name}",
            "title": template.title,
            "description": template.description,
            **_state(models, manifest is not None, folders),
            "size": str(size) if None not in sizes else "unknown",
        }
        if fit is None:
            fields.update(need_gb="unknown", rating="unknown")
        else:
            fields["need_gb"] = f"{fit.need_gb:g}"
            if fit.gpu_gb is not None:
                fields["gpu_gb"] = f"{fit.gpu_gb:g}"
            fields["rating"] = fit.rating
            if fit.rating == "tight":
                fields["note"] = TIGHT_NOTE
        licences = sorted({m.gated for m in models if m.gated})
        fields["requires"] = "HF_TOKEN" if licences else "none"
        if licences:
            fields["licence"] = ",".join(licences)
        if manifest is not None:
            fields.update(_update(_recorded_version(manifest), template.version))
        fields["time"] = times.time(workflow) if workflow else NOT_MEASURED
        reporter.item("TEMPLATE", template.name, **fields)
    list_custom(task, reporter, times)
    return ExitCode.OK


def _recorded_version(manifest: Manifest) -> str | None:
    """The Template `version` a Workflow was set up from (none before versions were recorded)."""
    source: Any = manifest.data.get("source")
    return as_str(cast(dict[str, Any], source).get("version")) if isinstance(source, dict) else None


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


def _state(models: list[_Model], workflow: bool, folders: ModelFolders | None) -> dict[str, str]:
    if folders is None:
        return {"state": "unknown"}
    missing: list[_Model] = []
    for model in models:
        if model.dest is None or folders.target(model.dest, model.filename) is None:
            return {"state": "unknown"}
        if folders.find(model.dest, model.filename) is None:
            missing.append(model)
    if workflow and not missing:
        return {"state": "installed"}
    if not workflow and len(missing) == len(models):
        return {"state": "not_installed"}
    sizes = [m.size for m in missing]
    remaining = str(sum(s for s in sizes if s is not None)) if None not in sizes else "unknown"
    return {"state": "partial", "remaining": remaining}


def _manifest_models(manifest: Manifest) -> list[_Model]:
    return [
        _Model(
            str(entry.get("filename", "")),
            as_str(entry.get("dest")),
            as_int(entry.get("size")),
            as_str(entry.get("gated")),
        )
        for entry in manifest.models
    ]


def _graph_models(template: CuratedTemplate, catalog: Catalog) -> list[_Model]:
    """The model files the Template's graph loads, placed and sized by the Catalog."""
    models: dict[str, _Model] = {}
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
                models.setdefault(value, _Model(value, entry.dest, entry.size, entry.gated))
            else:
                dest = LOADER_FOLDERS.get(f"{node.get('class_type')}.{key}")
                models.setdefault(value, _Model(value, dest, None, None))
    return list(models.values())
