"""VRAM rating of a Workflow: ok / tight / insufficient for this machine's largest GPU.

The need is estimated from the Workflow's model sizes (weights plus activations),
unless its Manifest says `min_vram_gb`. Printed as::

    VRAM <workflow> need_gb= [gpu_gb=] rating=ok|tight|insufficient|unknown

It informs and never blocks (`cg setup`, `cg doctor`).
"""

from __future__ import annotations

from typing import Any, cast

from comfy_gateway.host import Gpu
from comfy_gateway.manifest import Manifest
from comfy_gateway.output import GIB, Reporter
from comfy_gateway.values import as_int

VRAM_OVERHEAD = 1.15
"""Weights plus activations: a GPU with this much more VRAM than the models is `ok`."""
VRAM_TIGHT = 0.7
"""Down to this share of the models' size, offloading usually still works: `tight`."""


def manifest_model_bytes(manifest: Manifest) -> int:
    """The total size of the Manifest's models (those with a known size)."""
    return sum(as_int(m.get("size")) or 0 for m in manifest.models)


def rate_vram(
    workflow_id: str, manifest: Manifest, model_bytes: int, gpus: list[Gpu], reporter: Reporter
) -> None:
    """Print the `VRAM` line; nothing when neither sizes nor `min_vram_gb` are known."""
    override = cast(Any, manifest.data.get("min_vram_gb"))
    has_override = isinstance(override, (int, float)) and not isinstance(override, bool)
    if model_bytes <= 0 and not has_override:
        return
    need_gb = float(override) if has_override else round(model_bytes / GIB * VRAM_OVERHEAD, 1)
    if not gpus:
        reporter.item("VRAM", workflow_id, need_gb=f"{need_gb:g}", rating="unknown")
        return
    have_gb = round(max(g.vram_mib for g in gpus) / 1024, 1)
    if have_gb >= need_gb:
        rating = "ok"
    elif have_gb >= need_gb * VRAM_TIGHT:
        rating = "tight"
    else:
        rating = "insufficient"
    reporter.item("VRAM", workflow_id, need_gb=f"{need_gb:g}", gpu_gb=f"{have_gb:g}", rating=rating)
