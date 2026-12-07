"""The Predefined Templates: known-good Workflows shipped with the gateway.

Each Template is a folder next to this file holding the API-format
`workflow.json`, a hand-written `mapping.json` (Params, outputs, `prompt_guide`,
test overrides), `template.json` (title, description, `tasks`, `label`,
`pick_if`, `version`, `provenance`, and optionally a `manifest` seed) and
optionally `fixtures/<param>.<ext>`, reference inputs for its Test run. Their models are in
the bundled Catalog (`comfy_gateway/models/catalog.json`) with pinned URLs,
sizes and SHA-256. `cg setup template:<name>` uses a Predefined Template before
looking for one of ComfyUI's official templates of that name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

TEMPLATES_DIR = Path(__file__).parent
TEMPLATE_PREFIX = "template:"
"""A Source naming a Template, `template:<name>`: a Predefined Template when one has that
name, else one of ComfyUI's official templates (a Custom Workflow)."""
PROVENANCE_KEYS = ("iv_studio", "comfyui_template")
"""Where a Template's graph came from: the name of ComfyUI's official template for the
model (required) and, for one ported from iv-studio, iv-studio's graph or family (and
its commit)."""
MANIFEST_SEED_KEYS = ("min_vram_gb", "node_packs")
"""What a Template may seed into the Manifest of the Workflows set up from it."""


class TemplateError(ValueError):
    """A Predefined Template's `template.json` does not fit its schema."""


@dataclass(frozen=True)
class PredefinedTemplate:
    name: str
    path: Path

    def _json(self, filename: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads((self.path / filename).read_text(encoding="utf-8")))

    @cached_property
    def _info(self) -> dict[str, Any]:
        """`template.json`, read and checked once; raises TemplateError."""
        try:
            info = self._json("template.json")
        except (OSError, ValueError) as error:
            raise TemplateError(f"template.json: {error}") from error
        _check_info(info)
        return info

    def check(self) -> None:
        """Raise TemplateError when `template.json` does not fit its schema."""
        self._info  # noqa: B018 (reading it checks it)

    @property
    def spec(self) -> str:
        """The Source spec that sets this Template up: `template:<name>`."""
        return f"{TEMPLATE_PREFIX}{self.name}"

    @property
    def workflow(self) -> dict[str, Any]:
        return self._json("workflow.json")

    @property
    def mapping(self) -> dict[str, Any]:
        return self._json("mapping.json")

    @property
    def kind(self) -> str:
        return str(self.mapping.get("kind", ""))

    @property
    def title(self) -> str:
        return str(self._info.get("title", self.name))

    @property
    def description(self) -> str:
        return str(self._info.get("description", ""))

    @property
    def tasks(self) -> list[str]:
        """The Tasks this Template serves (one Template can serve several)."""
        return [str(task) for task in self._info.get("tasks", [])]

    @property
    def label(self) -> str:
        """`fast`, `balanced` or `best_quality`, relative to the other Templates of its Task."""
        return str(self._info.get("label", ""))

    @property
    def pick_if(self) -> str:
        return str(self._info.get("pick_if", ""))

    @property
    def version(self) -> str:
        return str(self._info.get("version", ""))

    @property
    def provenance(self) -> dict[str, str]:
        """`comfyui_template`, and `iv_studio` for one ported from iv-studio (PROVENANCE_KEYS)."""
        return cast(dict[str, str], self._info.get("provenance", {}))

    @property
    def manifest_seed(self) -> dict[str, Any]:
        """`min_vram_gb` and `node_packs` for the Manifest of a Workflow set up from it."""
        return cast(dict[str, Any], self._info.get("manifest", {}))

    @property
    def fixtures(self) -> list[Path]:
        folder = self.path / "fixtures"
        return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


def _check_info(info: dict[str, Any]) -> None:
    provenance = _object_of(info, "provenance", PROVENANCE_KEYS, required=True)
    if "comfyui_template" not in provenance:
        raise TemplateError("template.json: provenance.comfyui_template is missing")
    for key, value in provenance.items():
        if not isinstance(value, str) or not value.strip():
            raise TemplateError(f"template.json: provenance.{key} must be text")
    for key, value in _object_of(info, "manifest", MANIFEST_SEED_KEYS).items():
        if key == "min_vram_gb" and not _is_positive(value):
            raise TemplateError("template.json: manifest.min_vram_gb must be a positive number")
        if key == "node_packs" and not _are_packs(value):
            raise TemplateError(
                "template.json: manifest.node_packs must be a list of {repo, commit, classes?}"
            )


def _object_of(
    info: dict[str, Any], name: str, known: tuple[str, ...], *, required: bool = False
) -> dict[str, Any]:
    """`info[name]`, an object with only `known` keys ({} when absent and not required)."""
    value: Any = info.get(name) if required else info.get(name, {})
    if not isinstance(value, dict):
        raise TemplateError(f"template.json: {name} must be an object")
    found = cast(dict[str, Any], value)
    for key in found:
        if key not in known:
            raise TemplateError(f"template.json: {name}.{key} is not one of {', '.join(known)}")
    return found


def _is_positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _are_packs(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    for pack in cast(list[Any], value):
        if not isinstance(pack, dict):
            return False
        entry = cast(dict[str, Any], pack)
        if not all(isinstance(entry.get(key), str) for key in ("repo", "commit")):
            return False
        if "classes" in entry and not _are_names(entry["classes"]):
            return False
    return True


def _are_names(value: Any) -> bool:
    """A list of non-empty strings."""
    return isinstance(value, list) and all(
        isinstance(name, str) and name.strip() for name in cast(list[Any], value)
    )


def predefined() -> list[PredefinedTemplate]:
    """Every Predefined Template, by name."""
    return [
        PredefinedTemplate(p.name, p)
        for p in sorted(TEMPLATES_DIR.iterdir())
        if p.is_dir() and (p / "workflow.json").is_file() and (p / "mapping.json").is_file()
    ]


def find(name: str) -> PredefinedTemplate | None:
    return next((t for t in predefined() if t.name == name), None)


def named_by(spec: str) -> PredefinedTemplate | None:
    """The Predefined Template a Source spec names, or None (a file, a URL, or one of
    ComfyUI's official templates, all Custom Workflows)."""
    return find(spec.removeprefix(TEMPLATE_PREFIX)) if spec.startswith(TEMPLATE_PREFIX) else None
