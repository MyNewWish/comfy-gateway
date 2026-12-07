"""The Manifest: `workflows/<id>/manifest.json`, what is needed to recreate a Workflow.

Shape (keys other code does not know are kept as they are)::

    {
      "source": {"spec": "template:image_qwen_image"},
      "models": [{"filename", "dest", "url", "sha256"?, "size"?, ...}],
      ...
    }

`dest` is the models subfolder (`checkpoints`, `diffusion_models`, ...). Model
entries are keyed by `filename`; a later step (resolution, downloads, Approvals)
adds fields to the same entry rather than replacing it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from comfy_gateway.jsonfile import write_json
from comfy_gateway.sources import ModelLink


class ManifestError(ValueError):
    """manifest.json exists but cannot be read."""


@dataclass
class Manifest:
    data: dict[str, Any] = field(default_factory=dict[str, Any])

    @classmethod
    def load(cls, path: Path) -> Manifest:
        """The Manifest at `path`, empty when the file does not exist yet."""
        if not path.exists():
            return cls()
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ManifestError(f"{path.name} is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise ManifestError(f"{path.name} is not a JSON object")
        return cls(cast(dict[str, Any], data))

    def save(self, path: Path) -> None:
        write_json(path, self.data)

    @property
    def models(self) -> list[dict[str, Any]]:
        value = self.data.get("models")
        if not isinstance(value, list):
            value = []
            self.data["models"] = value
        return [cast(dict[str, Any], m) for m in cast(list[Any], value) if isinstance(m, dict)]

    def model(self, filename: str) -> dict[str, Any]:
        """The entry for `filename`, created when missing."""
        for entry in self.models:
            if entry.get("filename") == filename:
                return entry
        entry: dict[str, Any] = {"filename": filename}
        cast(list[Any], self.data["models"]).append(entry)
        return entry

    @property
    def node_packs(self) -> list[dict[str, Any]]:
        """Node pack entries: `{repo, commit, approval?, ...}` (see `comfy_gateway.trust`)."""
        value = self.data.get("node_packs")
        if not isinstance(value, list):
            value = []
            self.data["node_packs"] = value
        return [cast(dict[str, Any], p) for p in cast(list[Any], value) if isinstance(p, dict)]

    @property
    def source_spec(self) -> str:
        """The Source the Workflow was set up from (`template:<name>`, a file, a URL), or ""."""
        source: Any = self.data.get("source")
        spec = cast(dict[str, Any], source).get("spec") if isinstance(source, dict) else None
        return spec if isinstance(spec, str) else ""

    @property
    def source_version(self) -> str | None:
        """The Predefined Template `version` set up (None before versions were recorded)."""
        source: Any = self.data.get("source")
        version = cast(dict[str, Any], source).get("version") if isinstance(source, dict) else None
        return version if isinstance(version, str) else None

    def set_source(self, spec: str, version: str | None = None) -> None:
        """Record what the Workflow was set up from, with a Predefined Template's `version`."""
        self.data["source"] = {"spec": spec, **({"version": version} if version else {})}

    def apply_template_seed(self, seed: dict[str, Any]) -> None:
        """Take a Predefined Template's `min_vram_gb` and `node_packs`.

        The Template's values win, so a newer version's take effect on re-running
        setup; a Node pack entry already here keeps its other fields (an Approval,
        voided if the pinned commit changed).
        """
        if "min_vram_gb" in seed:
            self.data["min_vram_gb"] = seed["min_vram_gb"]
        for pack in cast(list[dict[str, Any]], seed.get("node_packs", [])):
            entry = next((e for e in self.node_packs if e.get("repo") == pack["repo"]), None)
            if entry is None:
                cast(list[Any], self.data["node_packs"]).append(dict(pack))
            else:
                entry.update(pack)

    def add_model_link(self, link: ModelLink) -> None:
        """Record a model link from the Source; fields already in the entry win."""
        entry = self.model(link.filename)
        entry.setdefault("dest", link.directory)
        entry.setdefault("url", link.url)
        if link.sha256:
            entry.setdefault("sha256", link.sha256)
