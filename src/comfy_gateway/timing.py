"""Measured run times: the inventory's `time` column.

A Workflow's time is the median `seconds` of this machine's successful Jobs of it
(Test runs and API/MCP jobs alike, read from every `job.json` under the Data
folder's `test-runs/` and `outputs/`) that ran at its Task's reference job: the
sizes `standard` sets (`comfy_gateway.levels`). A Job counts when each of those
sizes (width, height, duration) in its `cost` is within +/-12% of the reference
and it ran the Workflow's default `steps` (a one-step quick run does not count). With no such
Job, or no Task, the time is `not_measured`. Nothing about timing is shipped.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, cast

from comfy_gateway import levels
from comfy_gateway.config import Config
from comfy_gateway.jobs.runner import JOB_FILE
from comfy_gateway.mapping import MappingError
from comfy_gateway.workflows import WorkflowFolder

TOLERANCE = 0.12
NOT_MEASURED = "not_measured"


class RunTimes:
    """The recorded Jobs of a Project, read once, grouped by Workflow."""

    def __init__(self, config: Config | None) -> None:
        self._jobs: dict[str, list[dict[str, Any]]] = {}
        if config is None:
            return
        paths = [
            *config.test_runs_dir.glob(f"*/*/*/{JOB_FILE}"),
            *config.outputs_dir.glob(f"*/*/{JOB_FILE}"),
        ]
        for path in paths:
            job = _read(path)
            if job is not None and job.get("status") == "success":
                self._jobs.setdefault(str(job.get("workflow")), []).append(job)

    def time(self, folder: WorkflowFolder) -> str:
        """The median seconds of the Workflow's reference-job runs, or `not_measured`."""
        jobs = self._jobs.get(folder.path.name)
        if not jobs:
            return NOT_MEASURED
        try:
            loaded = folder.mapping()
        except MappingError:
            return NOT_MEASURED
        task = levels.workflow_task(folder, loaded)
        if task is None:
            return NOT_MEASURED
        plan = levels.plan("standard", task, loaded)
        defaults = {
            name: loaded.params[name].default
            for name in plan.defaults
            if name in loaded.params and isinstance(loaded.params[name].default, (int, float))
        }
        seconds = [
            float(job["seconds"])
            for job in jobs
            if isinstance(job.get("seconds"), (int, float))
            and _matches(_cost(job), plan.overrides, defaults)
        ]
        if not seconds:
            return NOT_MEASURED
        return f"{round(statistics.median(seconds), 1):g}"


def _cost(job: dict[str, Any]) -> dict[str, Any]:
    """The Job's cost Params (older `job.json` files have only `params`)."""
    cost = job.get("cost")
    if not isinstance(cost, dict):
        cost = job.get("params")
    return cast(dict[str, Any], cost) if isinstance(cost, dict) else {}


def _matches(cost: dict[str, Any], reference: dict[str, Any], defaults: dict[str, Any]) -> bool:
    for name, want in reference.items():
        got = cost.get(name)
        if not isinstance(got, (int, float)) or abs(got - want) > TOLERANCE * want:
            return False
    return all(cost.get(name) == want for name, want in defaults.items())


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], data) if isinstance(data, dict) else None
