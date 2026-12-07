"""What an inventory row (`cg templates`) says about a Workflow's models on this machine.

The same fields for a Predefined Template and for an installed Custom Workflow::

    state=installed|partial|not_installed|unknown [remaining=<bytes>] size=<bytes>|unknown
    need_gb=|unknown [gpu_gb=] rating=ok|tight|insufficient|unknown [note="slower, offloads"]
    requires=none|HF_TOKEN [licence=<url>]

`state` is `installed` when the Workflow is set up and all its models are on disk,
`partial` (with the bytes still to download) when some of that is there, `unknown`
when the models folders cannot be found (no Project, no `COMFY_ROOT`, or a remote
ComfyUI). `size` is the whole download. The VRAM rating is the one `cg setup`
prints (`comfy_gateway.models.vram`).
"""

from __future__ import annotations

from dataclasses import dataclass

from comfy_gateway import host
from comfy_gateway.comfy_client import ComfyClient
from comfy_gateway.config import Config
from comfy_gateway.host import Gpu
from comfy_gateway.manifest import Manifest
from comfy_gateway.models.prepare import ModelFolders
from comfy_gateway.models.vram import VramFit, min_vram_gb, vram_fit
from comfy_gateway.values import as_int, as_str

TIGHT_NOTE = "slower, offloads"


@dataclass(frozen=True)
class RowModel:
    """A model file a Workflow loads: where it goes, its size and licence, when known."""

    filename: str
    dest: str | None
    size: int | None
    gated: str | None


@dataclass(frozen=True)
class Machine:
    """This machine as the inventory sees it: its models folders and GPUs."""

    folders: ModelFolders | None
    """None outside a Project: what is on disk is unknown."""
    gpus: list[Gpu]

    @classmethod
    def probe(cls, config: Config | None) -> Machine:
        folders = None
        if config is not None:
            comfy = ComfyClient(config.comfy_url) if config.comfy_url else None
            folders = ModelFolders(config, comfy)
        return cls(folders, host.probe_gpus())


@dataclass(frozen=True)
class Fit:
    """A row's model fields, and its VRAM fit (None without sizes or an override)."""

    fields: dict[str, str]
    vram: VramFit | None

    @property
    def insufficient(self) -> bool:
        """Rated `insufficient`: hidden from the inventory unless `--all`."""
        return self.vram is not None and self.vram.rating == "insufficient"


def manifest_models(manifest: Manifest) -> list[RowModel]:
    return [
        RowModel(
            str(entry.get("filename", "")),
            as_str(entry.get("dest")),
            as_int(entry.get("size")),
            as_str(entry.get("gated")),
        )
        for entry in manifest.models
    ]


def fit(
    models: list[RowModel], *, manifest: Manifest | None, installed: bool, machine: Machine
) -> Fit:
    """The model fields of a row: `installed` when its Workflow is set up (`manifest` is its)."""
    sizes = [m.size for m in models]
    size = sum(s for s in sizes if s is not None)
    vram = vram_fit(
        [s for s in sizes if s], min_vram_gb(manifest) if manifest else None, machine.gpus
    )
    fields = {
        **_state(models, installed, machine.folders),
        "size": str(size) if None not in sizes else "unknown",
    }
    if vram is None:
        fields.update(need_gb="unknown", rating="unknown")
    else:
        fields.update(vram.fields())
        if vram.rating == "tight":
            fields["note"] = TIGHT_NOTE
    licences = sorted({m.gated for m in models if m.gated})
    fields["requires"] = "HF_TOKEN" if licences else "none"
    if licences:
        fields["licence"] = ",".join(licences)
    return Fit(fields, vram)


def _state(models: list[RowModel], workflow: bool, folders: ModelFolders | None) -> dict[str, str]:
    if folders is None:
        return {"state": "unknown"}
    missing: list[RowModel] = []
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
