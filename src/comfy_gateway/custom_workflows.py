"""The custom section of `cg templates`: the user's installed Custom Workflows.

One `TEMPLATE <id> section=custom tasks= kind= source= state= [remaining=] size=
need_gb= [gpu_gb=] rating= [note=] requires= [licence=] time=` line per installed
Workflow that was not set up from a Predefined Template, with the Tasks from
its Mapping (guessed at setup, corrected by the user), never a label, the model
fields of its Manifest (`comfy_gateway.model_fit`; rated `insufficient`, hidden
unless `--all`), and its measured `time` (`comfy_gateway.timing`) or
`not_measured`; then a
`TEMPLATE bring-your-own section=custom source=<file-or-url>` entry. Reads only
the Project folder, so it works with ComfyUI down, and outside a Project lists
only the bring-your-own entry.
"""

from __future__ import annotations

from comfy_gateway import templates
from comfy_gateway.config import Config, ConfigError
from comfy_gateway.manifest import Manifest, ManifestError
from comfy_gateway.mapping import MappingError
from comfy_gateway.model_fit import Machine, fit, manifest_models
from comfy_gateway.output import Reporter
from comfy_gateway.timing import RunTimes
from comfy_gateway.workflows import MANIFEST_FILE, WorkflowFolder, list_workflows

BRING_YOUR_OWN = "bring-your-own"


def list_custom(
    task: str | None,
    reporter: Reporter,
    *,
    show_all: bool = False,
    machine: Machine | None = None,
    times: RunTimes | None = None,
) -> None:
    """Print the custom section, only the Workflows serving `task` when given."""
    try:
        config = Config.load()
    except ConfigError:
        folders: list[WorkflowFolder] = []
        config = None
    else:
        folders = list_workflows(config.workflows_dir)
    times = times or RunTimes(config)
    machine = machine or Machine.probe(config)
    for folder in folders:
        spec = folder.source_spec()
        if templates.named_by(spec):
            continue
        try:
            loaded = folder.mapping()
        except MappingError as error:
            if task is None:
                reporter.item(
                    "TEMPLATE",
                    folder.path.name,
                    section="custom",
                    tasks="",
                    source=spec,
                    detail=f"invalid mapping: {error}",
                )
            continue
        if task is not None and task not in loaded.tasks:
            continue
        try:
            manifest = Manifest.load(folder.path / MANIFEST_FILE)
        except ManifestError:
            manifest = Manifest()
        row = fit(manifest_models(manifest), manifest=manifest, installed=True, machine=machine)
        if row.insufficient and not show_all:
            continue
        reporter.item(
            "TEMPLATE",
            folder.path.name,
            section="custom",
            tasks=",".join(loaded.tasks),
            kind=loaded.kind,
            source=spec,
            **row.fields,
            time=times.time(folder),
        )
    reporter.item(
        "TEMPLATE",
        BRING_YOUR_OWN,
        section="custom",
        source="<file-or-url>",
        title="Your own workflow file or URL",
        description="Set up any ComfyUI workflow file or URL with `cg setup <file-or-url>`; "
        "its Task is guessed from its inputs and outputs.",
    )
