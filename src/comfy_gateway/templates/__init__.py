"""The Predefined Templates: known-good Workflows shipped with the gateway.

Each Template is a folder next to this file holding the API-format
`workflow.json`, a hand-written `mapping.json` (Params, outputs, `prompt_guide`,
test overrides), `template.json` (title, description, `tasks`, `label`,
`pick_if`, `version`) and optionally
`fixtures/<param>.<ext>`, reference inputs for its Test run. Their models are in
the bundled Catalog (`comfy_gateway/models/catalog.json`) with pinned URLs,
sizes and SHA-256. `cg setup template:<name>` uses a Predefined Template before
looking for one of ComfyUI's official templates of that name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from comfy_gateway.mapping.schema import TASKS as TASKS

TEMPLATES_DIR = Path(__file__).parent
TEMPLATE_PREFIX = "template:"
"""A Source naming a Template, `template:<name>`: a Predefined Template when one has that
name, else one of ComfyUI's official templates (a Custom Workflow)."""


@dataclass(frozen=True)
class PredefinedTemplate:
    name: str
    path: Path

    def _json(self, filename: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads((self.path / filename).read_text(encoding="utf-8")))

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
        return str(self._json("template.json").get("title", self.name))

    @property
    def description(self) -> str:
        return str(self._json("template.json").get("description", ""))

    @property
    def tasks(self) -> list[str]:
        """The Tasks this Template serves (one Template can serve several)."""
        return [str(task) for task in self._json("template.json").get("tasks", [])]

    @property
    def label(self) -> str:
        """`fast`, `balanced` or `best_quality`, relative to the other Templates of its Task."""
        return str(self._json("template.json").get("label", ""))

    @property
    def pick_if(self) -> str:
        return str(self._json("template.json").get("pick_if", ""))

    @property
    def version(self) -> str:
        return str(self._json("template.json").get("version", ""))

    @property
    def fixtures(self) -> list[Path]:
        folder = self.path / "fixtures"
        return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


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
