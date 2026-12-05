"""Reading ComfyUI's node definitions (`GET /object_info`) and API-format graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

Graph = dict[str, Any]
NodeDefs = dict[str, Any]


@dataclass(frozen=True)
class FieldSpec:
    """One input of a node class as ComfyUI declares it."""

    type: str
    """INT, FLOAT, STRING, BOOLEAN, COMBO, or a link type such as IMAGE."""
    options: list[Any] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    default: Any = None
    upload: bool = False
    """A COMBO filled from an upload folder (LoadImage.image and the like)."""


def node_class_spec(defs: NodeDefs, cls: str) -> dict[str, Any] | None:
    spec = defs.get(cls)
    return cast(dict[str, Any], spec) if isinstance(spec, dict) else None


def field_spec(defs: NodeDefs, cls: str, name: str) -> FieldSpec | None:
    """The definition of `cls.name`, or None when the class or the field is unknown."""
    spec = node_class_spec(defs, cls)
    if spec is None:
        return None
    inputs = cast(dict[str, Any], spec.get("input") or {})
    for group in ("required", "optional"):
        fields = cast(dict[str, Any], inputs.get(group) or {})
        if name in fields:
            return _parse(fields[name])
    return None


def is_output_class(defs: NodeDefs, cls: str) -> bool:
    spec = node_class_spec(defs, cls)
    return bool(spec and spec.get("output_node"))


def _parse(raw: Any) -> FieldSpec:
    entry = cast(list[Any], raw) if isinstance(raw, list) else [raw]
    head: Any = entry[0] if entry else None
    opts = cast(dict[str, Any], entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
    upload = any(key.endswith("_upload") and value for key, value in opts.items())
    if isinstance(head, list):
        return FieldSpec("COMBO", options=list(cast(list[Any], head)), upload=upload)
    if head == "COMBO":
        options = opts.get("options")
        listed = list(cast(list[Any], options)) if isinstance(options, list) else []
        return FieldSpec("COMBO", options=listed, upload=upload)
    return FieldSpec(
        type=str(head),
        min=_num(opts.get("min")),
        max=_num(opts.get("max")),
        step=_num(opts.get("step")),
        default=opts.get("default"),
        upload=upload,
    )


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def nodes(graph: Graph) -> list[tuple[str, dict[str, Any]]]:
    """The graph's nodes in a stable order (numeric ids numerically)."""
    items = [(str(k), cast(dict[str, Any], v)) for k, v in graph.items() if isinstance(v, dict)]
    return sorted(items, key=lambda kv: (0, int(kv[0]), "") if kv[0].isdigit() else (1, 0, kv[0]))


def node_inputs(node: dict[str, Any]) -> dict[str, Any]:
    inputs = node.get("inputs")
    return cast(dict[str, Any], inputs) if isinstance(inputs, dict) else {}


def node_title(node: dict[str, Any]) -> str | None:
    meta = node.get("_meta")
    if isinstance(meta, dict):
        title = cast(dict[str, Any], meta).get("title")
        if isinstance(title, str):
            return title
    return None


def is_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(cast(list[Any], value)) == 2
        and isinstance(cast(list[Any], value)[0], (str, int))
    )
