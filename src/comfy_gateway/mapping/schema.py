"""The Mapping schema and its JSON form (`mapping.json` in a Workflow folder)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

PARAM_TYPES = ("string", "int", "number", "bool", "image", "mask", "video", "audio")
MEDIA_TYPES = ("image", "mask", "video", "audio")
OUTPUT_TYPES = ("image", "video", "audio", "text", "3d")
TASKS = ("text2image", "image2image", "text2video", "image2video", "text2audio", "reference2audio")
"""The fixed Tasks a Workflow can serve, separate from its `kind` (the output type)."""
RANDOM = "random"
"""A `default` that asks for a fresh random value per Job (seeds)."""


class MappingError(ValueError):
    """A Mapping file, or a request against it, does not fit the schema."""


@dataclass(frozen=True)
class Problem:
    """A validation failure or merge conflict, printed as one CLI line under `code`."""

    code: str
    detail: str
    param: str | None = None
    bind: str | None = None

    def fields(self) -> dict[str, str]:
        out = {"param": self.param, "bind": self.bind, "detail": self.detail}
        return {key: value for key, value in out.items() if value is not None}


@dataclass(frozen=True)
class Bind:
    """`<node id>.<field>` in the workflow graph, with the node's title when generated."""

    node: str
    field: str
    title: str | None = None

    @property
    def to(self) -> str:
        return f"{self.node}.{self.field}"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"to": self.to}
        if self.title is not None:
            out["title"] = self.title
        return out

    @classmethod
    def from_dict(cls, data: Any) -> Bind:
        if isinstance(data, str):
            data = {"to": data}
        obj = _obj(data, "bind")
        to = obj.get("to")
        if not isinstance(to, str) or "." not in to:
            raise MappingError(f'bind {to!r} is not "<node>.<field>"')
        node, _, name = to.partition(".")
        title = obj.get("title")
        return cls(node, name, title if isinstance(title, str) else None)


@dataclass
class Param:
    """A named, typed input of a Workflow and the Binds that receive its value.

    A Param with `from_` takes its value, when the client does not give it, from
    another Param through `transform` (a chain of Transform steps).
    `edited` marks a Param the user changed; regeneration keeps it as is.
    """

    type: str
    binds: list[Bind] = field(default_factory=list[Bind])
    required: bool = False
    default: Any = None
    min: float | None = None
    max: float | None = None
    multiple_of: int | None = None
    enum: list[Any] | None = None
    from_: str | None = None
    transform: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    description: str | None = None
    edited: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.description:
            out["description"] = self.description
        if self.required:
            out["required"] = True
        for key in ("default", "min", "max", "multiple_of", "enum"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.from_ is not None:
            out["from"] = self.from_
        if self.transform:
            out["transform"] = self.transform
        out["binds"] = [b.to_dict() for b in self.binds]
        if self.edited:
            out["edited"] = True
        return out

    @classmethod
    def from_dict(cls, name: str, data: Any) -> Param:
        obj = _obj(data, f"param {name}")
        kind = obj.get("type")
        if kind not in PARAM_TYPES:
            raise MappingError(
                f"param {name}: type {kind!r} is not one of {', '.join(PARAM_TYPES)}"
            )
        binds = obj.get("binds", [])
        transform: Any = obj.get("transform", [])
        if not isinstance(binds, list):
            raise MappingError(f"param {name}: binds must be a list")
        if isinstance(transform, dict):
            transform = [cast(dict[str, Any], transform)]
        if not isinstance(transform, list) or not all(
            isinstance(step, dict) for step in cast(list[Any], transform)
        ):
            raise MappingError(f"param {name}: transform must be a list of steps")
        enum = obj.get("enum")
        return cls(
            type=kind,
            binds=[Bind.from_dict(b) for b in cast(list[Any], binds)],
            required=bool(obj.get("required", False)),
            default=obj.get("default"),
            min=_number(obj.get("min"), name, "min"),
            max=_number(obj.get("max"), name, "max"),
            multiple_of=_int(obj.get("multiple_of"), name),
            enum=list(cast(list[Any], enum)) if isinstance(enum, list) else None,
            from_=_str(obj.get("from")),
            transform=cast(list[dict[str, Any]], transform),
            description=_str(obj.get("description")),
            edited=bool(obj.get("edited", False)),
        )


@dataclass(frozen=True)
class Output:
    node: str
    type: str
    name: str

    def to_dict(self) -> dict[str, Any]:
        return {"node": self.node, "type": self.type, "name": self.name}

    @classmethod
    def from_dict(cls, data: Any) -> Output:
        obj = _obj(data, "output")
        node, kind, name = obj.get("node"), obj.get("type"), obj.get("name")
        if not isinstance(node, (str, int)) or not isinstance(name, str):
            raise MappingError("an output needs a node and a name")
        if kind not in OUTPUT_TYPES:
            raise MappingError(f"output {name}: type {kind!r} is not one of {OUTPUT_TYPES}")
        return cls(str(node), kind, name)


@dataclass
class Mapping:
    """A Workflow's public interface: kind, Params, named outputs, prompt guide, test overrides.

    `tasks` are the Tasks a Custom Workflow serves (guessed at setup, the user may
    correct them); Predefined Templates name theirs in `template.json` instead.
    """

    id: str
    kind: str
    params: dict[str, Param] = field(default_factory=dict[str, Param])
    outputs: list[Output] = field(default_factory=list[Output])
    prompt_guide: str = ""
    test_overrides: dict[str, Any] = field(default_factory=dict[str, Any])
    tasks: list[str] = field(default_factory=list[str])

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind}
        if self.tasks:
            out["tasks"] = list(self.tasks)
        return out | {
            "params": {name: p.to_dict() for name, p in self.params.items()},
            "outputs": [o.to_dict() for o in self.outputs],
            "prompt_guide": self.prompt_guide,
            "test": {"overrides": self.test_overrides},
        }

    @classmethod
    def from_dict(cls, data: Any) -> Mapping:
        obj = _obj(data, "mapping")
        ident, kind = obj.get("id"), obj.get("kind")
        if not isinstance(ident, str) or not isinstance(kind, str):
            raise MappingError("a mapping needs an id and a kind")
        params = _obj(obj.get("params", {}), "params")
        outputs = obj.get("outputs", [])
        if not isinstance(outputs, list):
            raise MappingError("outputs must be a list")
        test = _obj(obj.get("test", {}), "test")
        tasks: Any = obj.get("tasks", [])
        if not isinstance(tasks, list) or not all(task in TASKS for task in cast(list[Any], tasks)):
            raise MappingError(f"tasks must be a list of: {', '.join(TASKS)}")
        return cls(
            id=ident,
            kind=kind,
            params={name: Param.from_dict(name, p) for name, p in params.items()},
            outputs=[Output.from_dict(o) for o in cast(list[Any], outputs)],
            prompt_guide=_str(obj.get("prompt_guide")) or "",
            test_overrides=dict(_obj(test.get("overrides", {}), "test.overrides")),
            tasks=[str(task) for task in cast(list[Any], tasks)],
        )


def _obj(data: Any, what: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise MappingError(f"{what} must be an object")
    return cast(dict[str, Any], data)


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _number(value: Any, name: str, key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MappingError(f"param {name}: {key} must be a number")
    return value


def _int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MappingError(f"param {name}: multiple_of must be a positive integer")
    return value
