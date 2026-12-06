"""VRAM rating of a Workflow: ok / tight / insufficient for this machine's largest GPU.

The need is estimated from the Workflow's model sizes (weights plus activations),
unless its Manifest says `min_vram_gb`. Printed as::

    VRAM <workflow> need_gb= [gpu_gb=] rating=ok|tight|insufficient|unknown

It informs and never blocks (`cg setup`, `cg doctor`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

from comfy_gateway.host import Gpu
from comfy_gateway.manifest import Manifest
from comfy_gateway.output import GIB, Reporter
from comfy_gateway.values import as_int

Rating = Literal["ok", "tight", "insufficient", "unknown"]
"""How a Workflow's models fit this machine's largest GPU (`unknown` without a GPU)."""
VRAM_OVERHEAD = 1.15
"""Weights plus activations: a GPU with this much more VRAM than the models is `ok`."""
VRAM_TIGHT = 0.7
"""Down to this share of the models' size, offloading usually still works: `tight`."""


def manifest_model_bytes(manifest: Manifest) -> int:
    """The total size of the Manifest's models (those with a known size)."""
    return sum(as_int(m.get("size")) or 0 for m in manifest.models)


@dataclass(frozen=True)
class VramFit:
    need_gb: float
    gpu_gb: float | None
    """This machine's largest GPU, None when no GPU was detected."""
    rating: Rating

    def fields(self) -> dict[str, str]:
        """`need_gb= [gpu_gb=] rating=`, as the `VRAM` line and the inventory show them."""
        fields = {"need_gb": f"{self.need_gb:g}"}
        if self.gpu_gb is not None:
            fields["gpu_gb"] = f"{self.gpu_gb:g}"
        fields["rating"] = self.rating
        return fields


def min_vram_gb(manifest: Manifest) -> float | None:
    """The Manifest's `min_vram_gb` override, when it is a number."""
    value = cast(Any, manifest.data.get("min_vram_gb"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def vram_fit(model_bytes: int, override: float | None, gpus: list[Gpu]) -> VramFit | None:
    """How the models fit this machine's largest GPU; None without a size or an override."""
    if model_bytes <= 0 and override is None:
        return None
    need_gb = override if override is not None else round(model_bytes / GIB * VRAM_OVERHEAD, 1)
    if not gpus:
        return VramFit(need_gb, None, "unknown")
    have_gb = round(max(g.vram_mib for g in gpus) / 1024, 1)
    rating: Rating
    if have_gb >= need_gb:
        rating = "ok"
    elif have_gb >= need_gb * VRAM_TIGHT:
        rating = "tight"
    else:
        rating = "insufficient"
    return VramFit(need_gb, have_gb, rating)


def rate_vram(
    workflow_id: str, manifest: Manifest, model_bytes: int, gpus: list[Gpu], reporter: Reporter
) -> None:
    """Print the `VRAM` line; nothing when neither sizes nor `min_vram_gb` are known."""
    fit = vram_fit(model_bytes, min_vram_gb(manifest), gpus)
    if fit is not None:
        reporter.item("VRAM", workflow_id, **fit.fields())
