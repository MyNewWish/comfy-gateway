"""`cg models [ids] [--verify]`: the models each Workflow's Manifest records, and whether
they are on this machine.

Lines, per model entry of each Manifest (Workflow id order)::

    MODEL <file> workflow= dest= present=yes path= [size=] [sha256=] [url=]
    MISSING_MODEL <file> workflow= dest= fix="cg setup --from-manifest <id>"
    VERIFIED / HASH_MISMATCH / UNVERIFIED <file> ...     (with --verify, present files)
    UNKNOWN_WORKFLOW <id>                                 (exit 1)

Exit 1 on an unknown Workflow id or a HASH_MISMATCH; a missing model only informs
(`cg setup --from-manifest` downloads it). Files are looked up where ComfyUI keeps
its models (`/internal/folder_paths` when it answers, else `COMFY_ROOT/models`);
nothing is downloaded or changed.
"""

from __future__ import annotations

from collections.abc import Sequence

from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.commands import load_config
from comfy_gateway.models.prepare import ModelFolders, verify_file
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.trust import manifests


def list_models(names: Sequence[str], *, verify: bool, reporter: Reporter) -> ExitCode:
    config = load_config(reporter)
    if config is None:
        return ExitCode.ERROR
    found = list(manifests(config))
    known = {m.workflow for m in found}
    unknown = [n for n in names if n not in known]
    for name in unknown:
        reporter.item("UNKNOWN_WORKFLOW", name, detail=f"no Manifest in workflows/{name}")
    if unknown:
        return ExitCode.ERROR
    comfy = ComfyClient(config.comfy_url) if config.comfy_url else None
    folders = ModelFolders(config, comfy)
    code = ExitCode.OK
    for item in found:
        if names and item.workflow not in names:
            continue
        for entry in item.manifest.models:
            filename = str(entry.get("filename", ""))
            dest = entry.get("dest")
            path = folders.find(dest, filename)
            if path is None:
                reporter.item(
                    "MISSING_MODEL",
                    filename,
                    workflow=item.workflow,
                    dest=str(dest or "?"),
                    fix=f"cg setup --from-manifest {item.workflow}",
                )
                continue
            fields = {"workflow": item.workflow, "dest": str(dest), "present": "yes"}
            fields["path"] = path.as_posix()
            for key in ("size", "sha256", "url"):
                if entry.get(key) is not None:
                    fields[key] = str(entry[key])
            reporter.item("MODEL", filename, **fields)
            if verify and not verify_file(filename, entry, path, reporter):
                code = ExitCode.ERROR
    return code
