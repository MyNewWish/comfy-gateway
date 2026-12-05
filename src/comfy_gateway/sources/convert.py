"""UI-format to API-format conversion with ComfyUI's node definitions.

What the ComfyUI frontend does on "Export (API)": widget values are matched to
the node definition's widget inputs in order (skipping the "control after
generate" value after seeds), links become `[<node id>, <output slot>]`, and
frontend-only nodes disappear: Notes are dropped, Reroutes are followed,
PrimitiveNodes give their value, muted nodes (mode 2) are dropped and bypassed
nodes (mode 4) pass the input of the matching type through.
"""

from __future__ import annotations

from typing import Any, cast

Graph = dict[str, Any]
NodeDefs = dict[str, Any]

VIRTUAL_NODES = frozenset({"Note", "MarkdownNote", "Reroute", "PrimitiveNode"})
"""Frontend-only nodes: never sent to ComfyUI, so never missing."""
WIDGET_TYPES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})
CONTROL_VALUES = frozenset({"fixed", "increment", "decrement", "randomize"})
SEED_NAMES = frozenset({"seed", "noise_seed"})
MUTED, BYPASSED = 2, 4
MAX_HOPS = 1000


class SourceError(Exception):
    """The Source cannot be read, holds no workflow or cannot be converted."""


def is_ui(workflow: dict[str, Any]) -> bool:
    return isinstance(workflow.get("nodes"), list)


def subgraph_ids(workflow: dict[str, Any]) -> set[str]:
    definitions = workflow.get("definitions")
    if not isinstance(definitions, dict):
        return set()
    subgraphs = cast(dict[str, Any], definitions).get("subgraphs")
    if not isinstance(subgraphs, list):
        return set()
    return {
        str(cast(dict[str, Any], s).get("id"))
        for s in cast(list[Any], subgraphs)
        if isinstance(s, dict)
    }


def ui_nodes(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = cast(list[Any], workflow.get("nodes") or [])
    return [cast(dict[str, Any], n) for n in nodes if isinstance(n, dict)]


def ui_to_api(workflow: dict[str, Any], node_defs: NodeDefs) -> Graph:
    """Convert a UI-format workflow to the API format ComfyUI executes."""
    nodes = {str(n.get("id")): n for n in ui_nodes(workflow)}
    links = _links(workflow)
    subgraphs = subgraph_ids(workflow)

    def source_of(link_id: Any, hops: int = 0) -> Any:
        """What a link delivers: `[node, slot]`, a literal (PrimitiveNode) or None (cut)."""
        if hops > MAX_HOPS or link_id is None or link_id not in links:
            return None
        node_id, slot = links[link_id]
        node = nodes.get(node_id)
        if node is None:
            return None
        cls, mode = node.get("type"), node.get("mode", 0)
        if mode == MUTED:
            return None
        if cls == "Reroute" or mode == BYPASSED:
            return source_of(_pass_through(node, slot), hops + 1)
        if cls == "PrimitiveNode":
            values = node.get("widgets_values")
            return cast(list[Any], values)[0] if isinstance(values, list) and values else None
        return [node_id, slot]

    graph: Graph = {}
    for node_id, node in nodes.items():
        cls = str(node.get("type"))
        if cls in VIRTUAL_NODES or node.get("mode", 0) in (MUTED, BYPASSED):
            continue
        if cls in subgraphs:
            raise SourceError(
                f"node {node_id} is a subgraph; subgraphs are not supported yet: "
                "unpack it in ComfyUI and export the workflow again"
            )
        definition = node_defs.get(cls)
        if not isinstance(definition, dict):
            raise SourceError(f"node {node_id}: ComfyUI does not know the node class {cls}")
        spec = cast(dict[str, Any], definition)
        inputs = _widget_values(node, spec)
        for slot in cast(list[Any], node.get("inputs") or []):
            if not isinstance(slot, dict):
                continue
            entry = cast(dict[str, Any], slot)
            if entry.get("link") is None:
                continue
            value = source_of(entry["link"])
            if value is not None:
                inputs[str(entry.get("name"))] = value
        title = str(node.get("title") or spec.get("display_name") or cls)
        graph[node_id] = {"inputs": inputs, "class_type": cls, "_meta": {"title": title}}
    return graph


def _links(workflow: dict[str, Any]) -> dict[Any, tuple[str, int]]:
    """Link id -> (origin node id, origin slot), from list or object links."""
    out: dict[Any, tuple[str, int]] = {}
    for raw in cast(list[Any], workflow.get("links") or []):
        if isinstance(raw, list) and len(cast(list[Any], raw)) >= 3:
            link = cast(list[Any], raw)
            out[link[0]] = (str(link[1]), int(link[2]))
        elif isinstance(raw, dict):
            link = cast(dict[str, Any], raw)
            out[link.get("id")] = (str(link.get("origin_id")), int(link.get("origin_slot", 0)))
    return out


def _pass_through(node: dict[str, Any], slot: int) -> Any:
    """The link feeding a Reroute, or a bypassed node's input matching output `slot`'s type."""
    raw = cast(list[Any], node.get("inputs") or [])
    inputs = [cast(dict[str, Any], i) for i in raw if isinstance(i, dict)]
    if node.get("type") == "Reroute":
        return inputs[0].get("link") if inputs else None
    outputs = cast(list[Any], node.get("outputs") or [])
    wanted = (
        cast(dict[str, Any], outputs[slot]).get("type")
        if slot < len(outputs) and isinstance(outputs[slot], dict)
        else None
    )
    for entry in inputs:
        if entry.get("link") is not None and entry.get("type") in (wanted, "*"):
            return entry["link"]
    return None


def _widget_values(node: dict[str, Any], definition: dict[str, Any]) -> dict[str, Any]:
    """The node's widget inputs, matched to `widgets_values` in definition order."""
    values: Any = node.get("widgets_values")
    widgets = _widget_inputs(definition)
    if isinstance(values, dict):
        named = cast(dict[str, Any], values)
        return {name: named[name] for name, _ in widgets if name in named}
    if not isinstance(values, list):
        return {}
    queue = list(cast(list[Any], values))
    out: dict[str, Any] = {}
    for name, spec in widgets:
        if not queue:
            break
        out[name] = queue.pop(0)
        if _has_control(name, spec) and queue and queue[0] in CONTROL_VALUES:
            queue.pop(0)
    return out


def _widget_inputs(definition: dict[str, Any]) -> list[tuple[str, list[Any]]]:
    """(name, spec) of each widget input, required then optional, in definition order."""
    inputs = cast(dict[str, Any], definition.get("input") or {})
    order = cast(dict[str, Any], definition.get("input_order") or {})
    out: list[tuple[str, list[Any]]] = []
    for group in ("required", "optional"):
        specs = cast(dict[str, Any], inputs.get(group) or {})
        names = cast(list[str], order.get(group) or list(specs))
        for name in names:
            spec = specs.get(name)
            if isinstance(spec, list) and spec and _is_widget(cast(list[Any], spec)[0]):
                out.append((name, cast(list[Any], spec)))
    return out


def _is_widget(kind: Any) -> bool:
    return isinstance(kind, list) or kind in WIDGET_TYPES


def _has_control(name: str, spec: list[Any]) -> bool:
    options = cast(dict[str, Any], spec[1]) if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if options.get("control_after_generate"):
        return True
    return spec[0] == "INT" and name in SEED_NAMES
