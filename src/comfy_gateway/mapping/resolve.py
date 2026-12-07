"""Turning a client request into final Param values and writing them into the graph."""

from __future__ import annotations

import copy
import random
from typing import Any, cast

from comfy_gateway.mapping.nodedefs import Graph, NodeDefs, is_link, node_class_spec, node_inputs
from comfy_gateway.mapping.schema import MEDIA_TYPES, RANDOM, Mapping, MappingError, Param
from comfy_gateway.mapping.transforms import apply_steps

MAX_RANDOM_SEED = 2**53 - 1
"""Random seeds stay exact in JSON clients that use doubles."""


def resolve(
    mapping: Mapping, request: dict[str, Any], *, rng: random.Random | None = None
) -> dict[str, Any]:
    """Final value of every Param that has one: given, derived (`from`), or default.

    A given value wins; then a value derived from its source Param (given or
    defaulted); then the Param's own default. `random`
    defaults become concrete seeds. Raises MappingError for unknown Params,
    missing required ones and values that break their constraints.
    """
    for name in request:
        if name not in mapping.params:
            raise MappingError(f"unknown param {name}")
    rng = rng or random.Random()
    resolved: dict[str, Any] = {}

    def value_of(name: str, seen: tuple[str, ...]) -> Any:
        if name in resolved:
            return resolved[name]
        if name in seen:
            raise MappingError(f"param {name}: `from` forms a cycle ({' -> '.join(seen)})")
        param = mapping.params[name]
        source = param.from_
        if source is not None and source not in mapping.params:
            raise MappingError(f"param {name}: from {source!r} is not a param")
        value = None
        if request.get(name) is not None:
            value = _checked(name, param, request[name], rng)
        elif source is not None and (base := value_of(source, (*seen, name))) is not None:
            value = _checked(name, param, apply_steps(param.transform, base), rng)
        elif param.default is not None:
            value = _checked(name, param, param.default, rng)
        resolved[name] = value
        return value

    values: dict[str, Any] = {}
    for name, param in mapping.params.items():
        value = value_of(name, ())
        if value is None:
            if param.required:
                raise MappingError(f"{name} is required")
            continue
        values[name] = value
    return values


def apply(
    graph: Graph, mapping: Mapping, values: dict[str, Any], node_defs: NodeDefs | None = None
) -> Graph:
    """A copy of `graph` with each value written to every Bind of its Param.

    Optional media Params without a value are pruned first (see `prune`), which
    needs `node_defs`: raises MappingError without them when `unset_media` names any.
    """
    unset = unset_media(mapping, values)
    if unset and node_defs is None:
        raise MappingError(f"pruning {', '.join(unset)} needs ComfyUI's node definitions")
    out = prune(graph, mapping, unset, node_defs or {})
    for name, value in values.items():
        param = mapping.params.get(name)
        if param is None:
            raise MappingError(f"unknown param {name}")
        for bind in param.binds:
            node = out.get(bind.node)
            if not isinstance(node, dict):
                raise MappingError(f"param {name}: node {bind.node} is not in the workflow")
            inputs = cast(dict[str, Any], node).setdefault("inputs", {})
            cast(dict[str, Any], inputs)[bind.field] = value
    return out


def unset_media(mapping: Mapping, values: dict[str, Any]) -> list[str]:
    """The optional media Params (images, masks, ...) that have no value: to be pruned."""
    return [
        name
        for name, param in mapping.params.items()
        if param.type in MEDIA_TYPES and not param.required and values.get(name) is None
    ]


def prune(graph: Graph, mapping: Mapping, params: list[str], node_defs: NodeDefs) -> Graph:
    """A copy of `graph` without the nodes the `params` bind to (their loaders).

    An input linked to a removed node is dropped when it is optional for its node
    (in the node definition's `optional`, or a V3 dynamic input such as
    `images.image_2`); a node that loses a required input is removed too, and so on.
    A node whose class `node_defs` does not know counts every input as required.
    """
    out = copy.deepcopy(graph)
    removed = {bind.node for name in params for bind in mapping.params[name].binds}
    while True:
        more: set[str] = set()
        for node_id, raw in out.items():
            if node_id in removed or not isinstance(raw, dict):
                continue
            node = cast(dict[str, Any], raw)
            inputs = node_inputs(node)
            cut = [k for k, v in inputs.items() if is_link(v) and str(v[0]) in removed]
            if any(_required(node_defs, str(node.get("class_type")), key) for key in cut):
                more.add(node_id)
            for key in cut:
                del inputs[key]
        if not more:
            break
        removed |= more
    return {node_id: node for node_id, node in out.items() if node_id not in removed}


def _required(node_defs: NodeDefs, cls: str, key: str) -> bool:
    spec = node_class_spec(node_defs, cls)
    if spec is None:
        return True
    inputs = cast(dict[str, Any], spec.get("input") or {})
    return key in cast(dict[str, Any], inputs.get("required") or {})


def _checked(name: str, param: Param, value: Any, rng: random.Random) -> Any:
    if value == RANDOM and param.type == "int":
        low = int(param.min) if param.min is not None else 0
        high = int(param.max) if param.max is not None else MAX_RANDOM_SEED
        return rng.randint(low, max(low, min(high, MAX_RANDOM_SEED)))
    value = _coerce(name, param, value)
    if param.enum is not None and value not in param.enum:
        options = ", ".join(str(v) for v in param.enum)
        raise MappingError(f"{name}: {value!r} is not one of {options}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if param.min is not None and value < param.min:
            raise MappingError(f"{name}: {value} is below the minimum {param.min}")
        if param.max is not None and value > param.max:
            raise MappingError(f"{name}: {value} is above the maximum {param.max}")
        if param.multiple_of and value % param.multiple_of:
            raise MappingError(f"{name}: {value} is not a multiple of {param.multiple_of}")
    return value


def _coerce(name: str, param: Param, value: Any) -> Any:
    kind = param.type
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "int" and is_number and float(value).is_integer():
        return int(value)
    if kind == "int" and is_number:
        return round(value)
    if kind == "number" and is_number:
        return value
    if kind == "bool" and isinstance(value, bool):
        return value
    if (kind == "string" or kind in MEDIA_TYPES) and isinstance(value, str):
        return value
    raise MappingError(f"{name}: expected {kind}, got {value!r}")
