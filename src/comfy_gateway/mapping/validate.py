"""Validating a Mapping against its graph and ComfyUI's node definitions.

Problem codes: MISSING_NODE, TITLE_CHANGED, UNKNOWN_NODE_CLASS, MISSING_FIELD,
TYPE_MISMATCH, OUT_OF_RANGE, BAD_ENUM, BAD_TRANSFORM, UNBOUND, MISSING_OUTPUT,
UNKNOWN_PARAM, PRUNES_OUTPUT, PRUNES_BIND.
"""

from __future__ import annotations

from typing import Any, cast

from comfy_gateway.mapping.nodedefs import (
    FieldSpec,
    Graph,
    NodeDefs,
    field_spec,
    is_output_class,
    node_class_spec,
    node_title,
    nodes,
)
from comfy_gateway.mapping.resolve import prune
from comfy_gateway.mapping.schema import MEDIA_TYPES, RANDOM, Mapping, Param, Problem
from comfy_gateway.mapping.transforms import check_step

_COMPATIBLE: dict[str, tuple[str, ...]] = {
    "string": ("STRING", "COMBO"),
    "int": ("INT",),
    "number": ("FLOAT", "INT"),
    "bool": ("BOOLEAN",),
}


def validate(graph: Graph, mapping: Mapping, node_defs: NodeDefs) -> list[Problem]:
    """Every problem found; an empty list means the Mapping can be served."""
    problems: list[Problem] = []
    for node_id, node in nodes(graph):
        cls = str(node.get("class_type"))
        if node_class_spec(node_defs, cls) is None:
            detail = f"node {node_id} uses {cls}, which ComfyUI does not know"
            problems.append(Problem("UNKNOWN_NODE_CLASS", detail))

    sources = {p.from_ for p in mapping.params.values() if p.from_}
    for name, param in mapping.params.items():
        problems += _check_param(graph, mapping, node_defs, name, param)
        if not param.binds and name not in sources:
            problems.append(Problem("UNBOUND", "has no binds and drives no other param", name))

    problems += _check_outputs(graph, mapping, node_defs)
    problems += _check_pruning(graph, mapping, node_defs)
    for name in mapping.test_overrides:
        if name not in mapping.params:
            problems.append(Problem("UNKNOWN_PARAM", f"test override {name} is not a param"))
    return problems


def check_binds(graph: Graph, name: str, param: Param) -> list[Problem]:
    """MISSING_NODE / TITLE_CHANGED for Binds that no longer fit the graph."""
    problems: list[Problem] = []
    for bind in param.binds:
        node = graph.get(bind.node)
        if not isinstance(node, dict):
            problems.append(
                Problem("MISSING_NODE", f"node {bind.node} is not in the workflow", name, bind.to)
            )
            continue
        title = node_title(cast(dict[str, Any], node))
        if bind.title is not None and title != bind.title:
            detail = f"node {bind.node} was {bind.title!r}, now {title!r}"
            problems.append(Problem("TITLE_CHANGED", detail, name, bind.to))
    return problems


def _check_param(
    graph: Graph, mapping: Mapping, defs: NodeDefs, name: str, param: Param
) -> list[Problem]:
    problems = check_binds(graph, name, param)
    problems += _check_transform(mapping, name, param)
    problems += _check_own_constraints(name, param)
    for bind in param.binds:
        node = graph.get(bind.node)
        if not isinstance(node, dict):
            continue
        cls = str(cast(dict[str, Any], node).get("class_type"))
        if node_class_spec(defs, cls) is None:
            continue  # reported once as UNKNOWN_NODE_CLASS
        spec = field_spec(defs, cls, bind.field)
        if spec is None:
            detail = f"{cls} has no input {bind.field}"
            problems.append(Problem("MISSING_FIELD", detail, name, bind.to))
            continue
        problems += _check_against_field(name, bind.to, param, spec)
    return problems


def _check_transform(mapping: Mapping, name: str, param: Param) -> list[Problem]:
    problems: list[Problem] = []
    if param.from_ is not None and param.from_ not in mapping.params:
        problems.append(Problem("BAD_TRANSFORM", f"from {param.from_!r} is not a param", name))
    if param.transform and param.from_ is None:
        problems.append(Problem("BAD_TRANSFORM", "a transform needs `from`", name))
    for step in param.transform:
        reason = check_step(step)
        if reason:
            problems.append(Problem("BAD_TRANSFORM", reason, name))
    return problems


def _check_own_constraints(name: str, param: Param) -> list[Problem]:
    value: Any = param.default
    if value is None or (value == RANDOM and param.type == "int"):
        return []
    if not _fits_type(param.type, value):
        return [Problem("TYPE_MISMATCH", f"default {value!r} is not a {param.type}", name)]
    if param.enum is not None and value not in param.enum:
        return [Problem("BAD_ENUM", f"default {value!r} is not in enum", name)]
    if _is_number(value):
        value = cast(float, value)
        if param.min is not None and value < param.min:
            return [Problem("OUT_OF_RANGE", f"default {value} is below min {param.min}", name)]
        if param.max is not None and value > param.max:
            return [Problem("OUT_OF_RANGE", f"default {value} is above max {param.max}", name)]
        if param.multiple_of and value % param.multiple_of:
            detail = f"default {value} is not a multiple of {param.multiple_of}"
            return [Problem("OUT_OF_RANGE", detail, name)]
    return []


def _check_against_field(name: str, to: str, param: Param, spec: FieldSpec) -> list[Problem]:
    if param.type in MEDIA_TYPES:
        if spec.type == "COMBO" and not spec.upload:
            detail = f"{param.type} param bound to a list without uploads"
            return [Problem("TYPE_MISMATCH", detail, name, to)]
        if spec.type not in ("COMBO", "STRING"):
            return [Problem("TYPE_MISMATCH", f"{param.type} param bound to {spec.type}", name, to)]
        return []
    if spec.type not in _COMPATIBLE.get(param.type, ()):
        return [Problem("TYPE_MISMATCH", f"{param.type} param bound to {spec.type}", name, to)]

    problems: list[Problem] = []
    if spec.type == "COMBO" and spec.options is not None:
        if param.from_ is None:
            candidates = [param.default, *(param.enum or [])]
        else:
            candidates = [param.default, *_enum_map_values(param)]
        for value in candidates:
            if value is not None and value not in spec.options:
                detail = f"{value!r} is not an option of {to}"
                problems.append(Problem("BAD_ENUM", detail, name, to))
    if spec.type in ("INT", "FLOAT"):
        default = param.default if _is_number(param.default) else None
        for label, value in (("default", default), ("min", param.min), ("max", param.max)):
            if value is None:
                continue
            if spec.min is not None and value < spec.min:
                detail = f"{label} {value} is below ComfyUI's minimum {spec.min} for {to}"
                problems.append(Problem("OUT_OF_RANGE", detail, name, to))
            if spec.max is not None and value > spec.max:
                detail = f"{label} {value} is above ComfyUI's maximum {spec.max} for {to}"
                problems.append(Problem("OUT_OF_RANGE", detail, name, to))
    return problems


def _check_pruning(graph: Graph, mapping: Mapping, defs: NodeDefs) -> list[Problem]:
    """PRUNES_OUTPUT / PRUNES_BIND: leaving out an optional media Param would remove an
    output node, or a node another Param writes to."""
    advice = "make it required, or link its loader only to optional inputs"
    problems: list[Problem] = []
    for name, param in mapping.params.items():
        if param.type not in MEDIA_TYPES or param.required:
            continue
        kept = prune(graph, mapping, [name], defs)
        lost = sorted({o.node for o in mapping.outputs if o.node in graph and o.node not in kept})
        if lost:
            detail = f"optional, but leaving it out removes output node {', '.join(lost)}: {advice}"
            problems.append(Problem("PRUNES_OUTPUT", detail, name))
        own = {bind.node for bind in param.binds}
        cut = {
            other: sorted({b.node for b in p.binds} & (set(graph) - set(kept) - own))
            for other, p in mapping.params.items()
            if other != name
        }
        cut = {other: nodes for other, nodes in cut.items() if nodes}
        if cut:
            which = "; ".join(f"node {', '.join(n)} of {other}" for other, n in cut.items())
            detail = f"optional, but leaving it out removes {which}: {advice}"
            problems.append(Problem("PRUNES_BIND", detail, name))
    return problems


def _check_outputs(graph: Graph, mapping: Mapping, defs: NodeDefs) -> list[Problem]:
    if not mapping.outputs:
        return [Problem("MISSING_OUTPUT", "the mapping declares no outputs")]
    problems: list[Problem] = []
    for output in mapping.outputs:
        node = graph.get(output.node)
        if not isinstance(node, dict):
            detail = f"output {output.name}: node {output.node} is not in the workflow"
            problems.append(Problem("MISSING_OUTPUT", detail))
            continue
        cls = str(cast(dict[str, Any], node).get("class_type"))
        if node_class_spec(defs, cls) is not None and not is_output_class(defs, cls):
            detail = f"output {output.name}: node {output.node} ({cls}) saves nothing"
            problems.append(Problem("MISSING_OUTPUT", detail))
    return problems


def _enum_map_values(param: Param) -> list[Any]:
    values: list[Any] = []
    for step in param.transform:
        table = step.get("enum_map")
        if isinstance(table, dict):
            values += list(cast(dict[str, Any], table).values())
    return values


def _fits_type(kind: str, value: Any) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return _is_number(value)
    if kind == "bool":
        return isinstance(value, bool)
    return isinstance(value, str)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
