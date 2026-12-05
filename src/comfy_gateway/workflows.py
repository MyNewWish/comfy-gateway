"""Workflow folders: `workflows/<id>/` holding the API-format graph, Mapping and Manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from comfy_gateway.mapping import Mapping, MappingError

WORKFLOW_FILE = "workflow.json"
MAPPING_FILE = "mapping.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class WorkflowFolder:
    path: Path

    @property
    def id(self) -> str:
        return self.path.name

    def graph(self) -> dict[str, Any]:
        """The API-format workflow; raises MappingError when unreadable."""
        data = _read_json(self.path / WORKFLOW_FILE)
        if not isinstance(data, dict):
            raise MappingError(f"{WORKFLOW_FILE} is not an API-format workflow object")
        return cast(dict[str, Any], data)

    def mapping(self) -> Mapping:
        """The Mapping; raises MappingError when missing, unreadable or off-schema."""
        return Mapping.from_dict(_read_json(self.path / MAPPING_FILE))

    def save_mapping(self, mapping: Mapping) -> None:
        text = json.dumps(mapping.to_dict(), indent=2, ensure_ascii=False) + "\n"
        (self.path / MAPPING_FILE).write_text(text, encoding="utf-8")


def list_workflows(workflows_dir: Path) -> list[WorkflowFolder]:
    """Every Workflow folder, by id."""
    if not workflows_dir.is_dir():
        return []
    return [
        WorkflowFolder(p)
        for p in sorted(workflows_dir.iterdir())
        if p.is_dir() and ((p / WORKFLOW_FILE).exists() or (p / MAPPING_FILE).exists())
    ]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise MappingError(f"{path.name} is missing") from error
    except (OSError, ValueError) as error:
        raise MappingError(f"{path.name} is not valid JSON: {error}") from error
