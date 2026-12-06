"""Which model files a workflow needs, and which of them this ComfyUI already has.

A required model is a loader input: a combo input (ComfyUI lists the choices)
whose value is a model file name. Its loader options are the files ComfyUI
lists for that input. A model counts as present when the options hold

1. the same name (nothing changes);
2. the same file name in another subfolder, or one of its Catalog entry's
   alternative names (exact names first, in the entry's order);
3. a file matching one of the entry's `accept` patterns (another version).

In cases 2 and 3 the workflow's input is rewritten to the name ComfyUI lists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from comfy_gateway.models.catalog import CatalogEntry, basename

MODEL_EXTENSIONS = (
    ".safetensors",
    ".sft",
    ".gguf",
    ".ckpt",
    ".pt",
    ".pt2",
    ".pth",
    ".bin",
    ".pkl",
    ".onnx",
)
PICKLE_EXTENSIONS = (".pt", ".pth", ".ckpt", ".bin", ".pkl")
"""Formats that can execute code when loaded (Trust, ADR 5)."""

LOADER_FOLDERS = {
    "CheckpointLoaderSimple.ckpt_name": "checkpoints",
    "CheckpointLoader.ckpt_name": "checkpoints",
    "ImageOnlyCheckpointLoader.ckpt_name": "checkpoints",
    "unCLIPCheckpointLoader.ckpt_name": "checkpoints",
    "UNETLoader.unet_name": "diffusion_models",
    "UnetLoaderGGUF.unet_name": "diffusion_models",
    "CLIPLoader.clip_name": "text_encoders",
    "DualCLIPLoader.clip_name1": "text_encoders",
    "DualCLIPLoader.clip_name2": "text_encoders",
    "TripleCLIPLoader.clip_name1": "text_encoders",
    "TripleCLIPLoader.clip_name2": "text_encoders",
    "TripleCLIPLoader.clip_name3": "text_encoders",
    "QuadrupleCLIPLoader.clip_name1": "text_encoders",
    "QuadrupleCLIPLoader.clip_name2": "text_encoders",
    "QuadrupleCLIPLoader.clip_name3": "text_encoders",
    "QuadrupleCLIPLoader.clip_name4": "text_encoders",
    "VAELoader.vae_name": "vae",
    "LoraLoader.lora_name": "loras",
    "LoraLoaderModelOnly.lora_name": "loras",
    "CLIPVisionLoader.clip_name": "clip_vision",
    "ControlNetLoader.control_net_name": "controlnet",
    "DiffControlNetLoader.control_net_name": "controlnet",
    "UpscaleModelLoader.model_name": "upscale_models",
    "LatentUpscaleModelLoader.model_name": "latent_upscale_models",
    "StyleModelLoader.style_model_name": "style_models",
    "GLIGENLoader.gligen_name": "gligen",
    "HypernetworkLoader.hypernetwork_name": "hypernetworks",
    "PhotoMakerLoader.photomaker_model_name": "photomaker",
    "ModelPatchLoader.name": "model_patches",
    "AudioEncoderLoader.audio_encoder_name": "audio_encoders",
}
"""The models folder of well-known loader inputs, for models no link or Catalog places."""


@dataclass
class Requirement:
    filename: str
    """The file name the Source's workflow uses (the Manifest entry's key)."""
    binds: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """Every `(node id, input)` that loads it."""
    options: list[str] = field(default_factory=list[str])
    """The files ComfyUI lists for those inputs."""

    @property
    def bind_names(self) -> list[str]:
        return [f"{node}.{name}" for node, name in self.binds]

    @property
    def is_pickle(self) -> bool:
        return self.filename.lower().endswith(PICKLE_EXTENSIONS)

    def folder_hint(self, graph: dict[str, Any]) -> str | None:
        for node, name in self.binds:
            cls = cast(dict[str, Any], graph.get(node) or {}).get("class_type")
            folder = LOADER_FOLDERS.get(f"{cls}.{name}")
            if folder:
                return folder
        return None


def required_models(graph: dict[str, Any], node_defs: dict[str, Any]) -> list[Requirement]:
    """The model files the graph's loader inputs name, in node order."""
    found: dict[str, Requirement] = {}
    for node_id in sorted(graph, key=_node_order):
        node: Any = graph[node_id]
        if not isinstance(node, dict):
            continue
        node = cast(dict[str, Any], node)
        inputs: Any = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for name, value in cast(dict[str, Any], inputs).items():
            if not isinstance(value, str) or not value.lower().endswith(MODEL_EXTENSIONS):
                continue
            options = combo_options(node_defs, str(node.get("class_type")), name)
            if options is None:
                continue
            requirement = found.setdefault(value, Requirement(value))
            requirement.binds.append((node_id, name))
            requirement.options += [o for o in options if o not in requirement.options]
    return list(found.values())


def bound_requirement(
    filename: str, binds: list[str], graph: dict[str, Any], node_defs: dict[str, Any]
) -> Requirement:
    """A Requirement from a Manifest entry's binds (`<node>.<input>`) on a saved graph."""
    requirement = Requirement(filename)
    for bind in binds:
        node_id, _, name = bind.partition(".")
        node: Any = graph.get(node_id)
        if not isinstance(node, dict) or not name:
            continue
        cls = str(cast(dict[str, Any], node).get("class_type"))
        requirement.binds.append((node_id, name))
        options = combo_options(node_defs, cls, name) or []
        requirement.options += [o for o in options if o not in requirement.options]
    return requirement


def combo_options(node_defs: dict[str, Any], cls: str, name: str) -> list[str] | None:
    """The choices ComfyUI offers for a combo input, None for any other input."""
    info: Any = node_defs.get(cls)
    if not isinstance(info, dict):
        return None
    inputs: Any = cast(dict[str, Any], info).get("input")
    if not isinstance(inputs, dict):
        return None
    for group in ("required", "optional"):
        specs: Any = cast(dict[str, Any], inputs).get(group)
        if not isinstance(specs, dict):
            continue
        spec: Any = cast(dict[str, Any], specs).get(name)
        if not isinstance(spec, list) or not spec:
            continue
        head: Any = cast(list[Any], spec)[0]
        if isinstance(head, list):
            return [str(o) for o in cast(list[Any], head)]
        if head == "COMBO" and len(cast(list[Any], spec)) > 1:
            extra: Any = cast(list[Any], spec)[1]
            options: Any = (
                cast(dict[str, Any], extra).get("options") if isinstance(extra, dict) else None
            )
            if isinstance(options, list):
                return [str(o) for o in cast(list[Any], options)]
    return None


def match(filename: str, options: list[str], entry: CatalogEntry | None) -> str | None:
    """The option that is this model, or None when ComfyUI does not have it."""
    if filename in options:
        return filename
    names = [basename(filename)]
    if entry is not None:
        names += [n for n in entry.names if n not in names]
    for name in names:
        for option in options:
            if basename(option) == name:
                return option
    if entry is not None:
        for option in options:
            if entry.accepts(option):
                return option
    return None


def rewrite(graph: dict[str, Any], requirement: Requirement, name: str) -> None:
    """Point every input that loads `requirement` at `name`."""
    for node_id, input_name in requirement.binds:
        cast(dict[str, Any], graph[node_id]["inputs"])[input_name] = name


def _node_order(node_id: str) -> tuple[int, str]:
    return (int(node_id), "") if node_id.isdigit() else (1 << 62, node_id)
