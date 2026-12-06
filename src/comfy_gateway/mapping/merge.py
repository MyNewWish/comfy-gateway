"""Merging a regenerated Mapping with the one on disk, keeping the user's edits."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from comfy_gateway.mapping.nodedefs import Graph
from comfy_gateway.mapping.schema import Mapping, Output, Problem
from comfy_gateway.mapping.validate import check_binds


@dataclass
class Merged:
    mapping: Mapping
    conflicts: list[Problem]
    """Kept (edited) Params whose Binds no longer fit the new graph."""


def merge(existing: Mapping, generated: Mapping, graph: Graph) -> Merged:
    """Regenerated Params replace the old ones, except Params marked `edited`.

    Edited Params (including ones the user added) are kept unchanged; any of
    their Binds whose node vanished or was retitled is reported as a conflict
    rather than dropped. The id, kind, `tasks`, `prompt_guide` and test overrides
    the user set are kept; output names the user chose are kept for nodes still saved.
    """
    params = copy.deepcopy(generated.params)
    conflicts: list[Problem] = []
    for name, param in existing.params.items():
        if not param.edited:
            continue
        params[name] = copy.deepcopy(param)
        conflicts += check_binds(graph, name, param)

    old_names = {o.node: o.name for o in existing.outputs}
    outputs = [Output(o.node, o.type, old_names.get(o.node, o.name)) for o in generated.outputs]
    return Merged(
        mapping=Mapping(
            id=existing.id,
            kind=existing.kind,
            params=params,
            outputs=outputs,
            prompt_guide=existing.prompt_guide or generated.prompt_guide,
            test_overrides={**generated.test_overrides, **existing.test_overrides},
            tasks=list(existing.tasks or generated.tasks),
        ),
        conflicts=conflicts,
    )
