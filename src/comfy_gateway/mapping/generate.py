"""Generating a Mapping by recognising common nodes in an API-format workflow.

- text encoders give `prompt` (or `negative_prompt` when a sampler's `negative`
  input links to them), and `lyrics` for music encoders;
- empty latents and image-to-video nodes give `width`, `height`, `frames`,
  `batch_size`, and `duration` for audio latents;
- samplers, noise and scheduler nodes give `seed` (default `random`) and `steps`;
- loaders give `image`/`mask`/`audio`/`video` (`image_1`, `image_2`, ... when several);
- save nodes give named outputs (preview nodes only when nothing is saved);
- the Tasks are guessed from the media inputs and outputs (`guess_tasks`).

Nodes that share a role share one Param with several Binds. Limits come from the
node definitions when given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from comfy_gateway.mapping.nodedefs import (
    Graph,
    NodeDefs,
    field_spec,
    is_link,
    node_inputs,
    node_title,
    nodes,
)
from comfy_gateway.mapping.schema import MEDIA_TYPES, RANDOM, Bind, Mapping, Output, Param

TEXT_FIELDS = ("text", "prompt", "tags", "clip_l", "t5xxl")
LOADERS: dict[str, tuple[str, str]] = {
    "LoadImage": ("image", "image"),
    "LoadImageMask": ("image", "mask"),
    "LoadAudio": ("audio", "audio"),
    "LoadVideo": ("file", "video"),
    "VHS_LoadVideo": ("video", "video"),
}
SAVE_OUTPUTS: dict[str, str] = {
    "SaveImage": "image",
    "SaveVideo": "video",
    "SaveWEBM": "video",
    "SaveAnimatedWEBP": "video",
    "SaveAnimatedPNG": "video",
    "VHS_VideoCombine": "video",
    "SaveAudio": "audio",
    "SaveAudioMP3": "audio",
    "SaveAudioOpus": "audio",
    "SaveGLB": "3d",
    "SaveText": "text",
}
PREVIEW_OUTPUTS: dict[str, str] = {
    "PreviewImage": "image",
    "PreviewAudio": "audio",
    "PreviewAny": "text",
    "ShowText|pysssss": "text",
}
TEST_SIZE = 256


@dataclass
class _Builder:
    graph: Graph
    defs: NodeDefs | None
    params: dict[str, Param]

    def bind(self, name: str, node_id: str, field: str, kind: str, **extra: Any) -> None:
        node = self.graph[node_id]
        value = node_inputs(node)[field]
        bind = Bind(node_id, field, node_title(node))
        param = self.params.get(name)
        if param is None:
            param = Param(type=kind, default=value, **extra)
            self._limits(param, str(node.get("class_type")), field)
            self.params[name] = param
        param.binds.append(bind)

    def _limits(self, param: Param, cls: str, field: str) -> None:
        spec = field_spec(self.defs, cls, field) if self.defs else None
        if spec is None or param.type not in ("int", "number"):
            return
        param.min, param.max = spec.min, spec.max
        if param.type == "int" and spec.step and spec.step > 1 and spec.step == int(spec.step):
            param.multiple_of = int(spec.step)


def generate(workflow_id: str, graph: Graph, node_defs: NodeDefs | None = None) -> Mapping:
    """A Mapping for `graph`, with limits from ComfyUI's node definitions when given."""
    builder = _Builder(graph, node_defs, {})
    negatives = _negative_sources(graph)
    media: list[tuple[str, str, str]] = []
    for node_id, node in nodes(graph):
        cls = str(node.get("class_type", ""))
        inputs = node_inputs(node)

        def literal(field: str, types: tuple[type, ...], inputs: dict[str, Any] = inputs) -> bool:
            value = inputs.get(field)
            return isinstance(value, types) and not isinstance(value, bool) and not is_link(value)

        if "TextEncode" in cls:
            for field in TEXT_FIELDS:
                if literal(field, (str,)):
                    name = "negative_prompt" if node_id in negatives else "prompt"
                    builder.bind(name, node_id, field, "string", required=name == "prompt")
            if literal("lyrics", (str,)):
                builder.bind("lyrics", node_id, "lyrics", "string")
        if "Latent" in cls or "ToVideo" in cls:
            for field, name in [
                ("width", "width"),
                ("height", "height"),
                ("length", "frames"),
                ("batch_size", "batch_size"),
            ]:
                if literal(field, (int,)):
                    builder.bind(name, node_id, field, "int")
            if literal("seconds", (int, float)):
                builder.bind("duration", node_id, "seconds", "number")
        if "Sampler" in cls or "Noise" in cls:
            for field in ("seed", "noise_seed"):
                if literal(field, (int,)):
                    builder.bind("seed", node_id, field, "int")
                    builder.params["seed"].default = RANDOM
        if ("Sampler" in cls or "Scheduler" in cls) and literal("steps", (int,)):
            builder.bind("steps", node_id, "steps", "int")
        if cls in LOADERS:
            field, kind = LOADERS[cls]
            if literal(field, (str,)):
                media.append((node_id, field, kind))

    for kind in ("image", "mask", "video", "audio"):
        loaders = [(node_id, field) for node_id, field, k in media if k == kind]
        for index, (node_id, field) in enumerate(loaders, start=1):
            name = kind if len(loaders) == 1 else f"{kind}_{index}"
            builder.bind(name, node_id, field, kind, required=True)
            builder.params[name].default = None

    outputs = _outputs(graph)
    return Mapping(
        id=workflow_id,
        kind=_kind(outputs, media),
        params=builder.params,
        outputs=outputs,
        test_overrides=_test_overrides(builder.params),
        tasks=guess_tasks(builder.params, outputs),
    )


def guess_tasks(params: dict[str, Param], outputs: list[Output]) -> list[str]:
    """The Tasks a Workflow serves, from its media Params and named outputs.

    Video or image output: from an image input (image2video, image2image) or from
    no media input (text2video, text2image). Audio output: from an audio input
    (reference2audio) or from none (text2audio). Other shapes get no Task.
    """
    inputs = {p.type for p in params.values() if p.type in MEDIA_TYPES}
    made = {o.type for o in outputs}
    rules = [
        ("video", "image", "image2video", "text2video"),
        ("image", "image", "image2image", "text2image"),
        ("audio", "audio", "reference2audio", "text2audio"),
    ]
    tasks: list[str] = []
    for output, reference, with_input, from_text in rules:
        if output not in made:
            continue
        if not inputs:
            tasks.append(from_text)
        elif inputs == {reference} or (reference == "image" and inputs == {"image", "mask"}):
            tasks.append(with_input)
    return tasks


def _negative_sources(graph: Graph) -> set[str]:
    sources: set[str] = set()
    for _, node in nodes(graph):
        value: Any = node_inputs(node).get("negative")
        if is_link(value):
            sources.add(str(cast(list[Any], value)[0]))
    return sources


def _outputs(graph: Graph) -> list[Output]:
    found: list[tuple[str, str]] = []
    for table in (SAVE_OUTPUTS, PREVIEW_OUTPUTS):
        found = [
            (node_id, table[str(node.get("class_type"))])
            for node_id, node in nodes(graph)
            if str(node.get("class_type")) in table
        ]
        if found:
            break
    outputs: list[Output] = []
    for node_id, kind in found:
        same = [n for n, k in found if k == kind]
        name = kind if len(same) == 1 else f"{kind}_{same.index(node_id) + 1}"
        outputs.append(Output(node_id, kind, name))
    return outputs


def _kind(outputs: list[Output], media: list[tuple[str, str, str]]) -> str:
    types = {o.type for o in outputs}
    for kind in ("video", "audio", "3d"):
        if kind in types:
            return kind
    if "image" in types:
        return "image_edit" if any(k == "image" for _, _, k in media) else "image"
    return "text" if "text" in types else "image"


def _test_overrides(params: dict[str, Param]) -> dict[str, Any]:
    """Cheap values for a Test run: one sampling step and a small size."""
    overrides: dict[str, Any] = {}
    steps = params.get("steps")
    if steps is not None:
        overrides["steps"] = int(steps.min or 1)
    for name in ("width", "height"):
        param = params.get(name)
        if param is None or not isinstance(param.default, int):
            continue
        size = min(param.default, TEST_SIZE)
        step = param.multiple_of or 1
        size = max(size - size % step, int(param.min or step))
        overrides[name] = size
    return overrides
