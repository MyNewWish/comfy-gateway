"""Gateway: what one `cg serve` process serves, shared by the OpenAI routes and MCP.

`start` brings ComfyUI up in the background (launching it when it is local, down
and `COMFY_AUTOSTART` is not false, with its console captured in the Data
folder's `logs/comfyui.log`), then loads and validates every Workflow once.
Until then `ready` is False and routes answer 503. A Workflow whose Mapping
cannot be read or fails validation is skipped with a logged error; the others
are served. Mapping changes take effect on restart (no hot reload).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_gateway import host, mapping
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable, State, health
from comfy_gateway.config import NO_COMFY_URL, Config, is_local_url
from comfy_gateway.jobs import Jobs
from comfy_gateway.mapping import Mapping, MappingError, Param
from comfy_gateway.workflows import WorkflowFolder, list_workflows

log = logging.getLogger("comfy_gateway.server")

COMFY_CONSOLE_LOG = "comfyui.log"
LAUNCH_WAIT_S = 360.0
"""How long a launched ComfyUI may take to answer before an error is logged."""
POLL_S = 0.5
MEDIA_HINT = "a local path (under the allowed input folders), an http(s) URL, a data: URL or base64"
JSON_TYPES = {"string": "string", "int": "integer", "number": "number", "bool": "boolean"}
"""JSON schema types of the non-media Param types; media Params are strings."""


@dataclass(frozen=True)
class ServedWorkflow:
    """A Workflow that passed validation at start: its folder and Mapping."""

    folder: WorkflowFolder
    mapping: Mapping

    @property
    def id(self) -> str:
        return self.folder.id

    @property
    def untested(self) -> bool:
        """Marked untested (a skipped Test run, or one waiting for a restart); still served.

        Read from the Workflow folder each time, so a `cg test` while serving shows.
        """
        return self.folder.untested

    def outputs_of(self, kind: str) -> bool:
        return any(o.type == kind for o in self.mapping.outputs)

    def params_of(self, *kinds: str) -> list[str]:
        """Names of Params of these types, `image` before `image_1`, `image_2`, ..."""
        names = [n for n, p in self.mapping.params.items() if p.type in kinds]
        return sorted(names, key=_natural)

    def describe(self) -> dict[str, Any]:
        """Id, kind, untested, the Params as JSON schema, outputs and `prompt_guide`.

        What MCP's `describe_workflow` and `GET /v1/models/{model}` return.
        """
        return {
            "id": self.id,
            "kind": self.mapping.kind,
            "untested": self.untested,
            "params": self.params_schema(),
            "outputs": [{"name": o.name, "type": o.type} for o in self.mapping.outputs],
            "prompt_guide": self.mapping.prompt_guide,
        }

    def params_schema(self) -> dict[str, Any]:
        """The Params as a JSON schema object; media Params carry `x-param-type`."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for name, param in self.mapping.params.items():
            properties[name] = _param_schema(param)
            if param.required and param.default is None and param.from_ is None:
                required.append(name)
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema


class Gateway:
    """The served Workflows, the Jobs runner and ComfyUI's readiness for one process."""

    def __init__(self, config: Config) -> None:
        if not config.comfy_url:
            raise ComfyUnavailable(NO_COMFY_URL)
        self.config = config
        self.comfy_url: str = config.comfy_url
        self.jobs = Jobs(config)
        self.workflows: dict[str, ServedWorkflow] = {}
        self.comfy_process: Any = None
        """The ComfyUI process this gateway launched, if any."""
        self._ready = threading.Event()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def ready(self) -> bool:
        """ComfyUI answered and the Workflows are loaded."""
        return self._ready.is_set()

    def start(self) -> None:
        """Bring ComfyUI up and load Workflows on a background thread; returns at once."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._bring_up, name="cg-startup", daemon=True)
        self._thread.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def close(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.jobs.close()

    def workflow(self, workflow_id: str) -> ServedWorkflow | None:
        return self.workflows.get(workflow_id)

    def _bring_up(self) -> None:
        launched_at: float | None = None
        warned = False
        while not self._stopping.is_set():
            state = health(self.comfy_url).state
            if state == State.UP:
                try:
                    self._load_workflows()
                except ComfyUnavailable as error:
                    log.warning("ComfyUI stopped answering while loading Workflows: %s", error)
                else:
                    self._ready.set()
                    return
            elif state == State.DOWN and launched_at is None and self._may_launch():
                launched_at = time.monotonic()
                self._launch()
            elif not warned:
                warned = True
                why = "busy" if state == State.BUSY else "down"
                log.warning(
                    "ComfyUI at %s is %s; answering 503 until it is up", self.comfy_url, why
                )
            if launched_at is not None and time.monotonic() - launched_at > LAUNCH_WAIT_S:
                log.error("ComfyUI did not come up within %.0fs of launching", LAUNCH_WAIT_S)
                launched_at = float("inf")
            self._stopping.wait(POLL_S)

    def _may_launch(self) -> bool:
        config = self.config
        if not config.comfy_autostart:
            log.info("COMFY_AUTOSTART=false: not starting ComfyUI")
            return False
        if not is_local_url(self.comfy_url):
            return False
        if not config.comfy_launcher:
            log.error("ComfyUI is down and COMFY_LAUNCHER is not set; run `cg doctor`")
            return False
        return True

    def _launch(self) -> None:
        launcher = self.config.comfy_launcher or ""
        console = self.config.logs_dir / COMFY_CONSOLE_LOG
        log.info("starting ComfyUI with %s (console: %s)", launcher, console)
        try:
            self.comfy_process = host.launch(launcher, self.config.comfy_python, console)
        except host.LaunchError as error:
            log.error("could not start ComfyUI: %s", error)

    def _load_workflows(self) -> None:
        node_defs = ComfyClient(self.comfy_url).object_info()
        served: dict[str, ServedWorkflow] = {}
        for folder in list_workflows(self.config.workflows_dir):
            try:
                graph = folder.graph()
                loaded = folder.mapping()
            except MappingError as error:
                log.error("Workflow %s skipped: %s", folder.id, error)
                continue
            problems = mapping.validate(graph, loaded, node_defs)
            if problems:
                details = "; ".join(f"{p.code} {p.detail}" for p in problems)
                log.error("Workflow %s skipped: %d problems: %s", folder.id, len(problems), details)
                continue
            served[folder.id] = ServedWorkflow(folder, loaded)
            log.info("Workflow %s loaded (%s)", folder.id, loaded.kind)
        self.workflows = served
        log.info("serving %d Workflows from %s", len(served), self.config.workflows_dir)


def file_path(config: Config, relative: str) -> Path | None:
    """A file under the Data folder's outputs named by `relative`, or None if outside it."""
    base = config.outputs_dir.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        return None
    return path


def _param_schema(param: Param) -> dict[str, Any]:
    out: dict[str, Any] = {"type": JSON_TYPES.get(param.type, "string")}
    notes: list[str] = []
    if param.description:
        notes.append(param.description)
    if param.type not in JSON_TYPES:
        out["x-param-type"] = param.type
        notes.append(f"{param.type}: {MEDIA_HINT}")
    if param.default == "random":
        notes.append("omit for a random value")
    elif param.default is not None:
        out["default"] = param.default
    if param.min is not None:
        out["minimum"] = param.min
    if param.max is not None:
        out["maximum"] = param.max
    if param.multiple_of is not None:
        out["multipleOf"] = param.multiple_of
    if param.enum is not None:
        out["enum"] = param.enum
    if param.from_ is not None:
        notes.append(f"derived from {param.from_} when omitted")
    if notes:
        out["description"] = "; ".join(notes)
    return out


def _natural(name: str) -> tuple[str, int]:
    stem, _, number = name.rpartition("_")
    if stem and number.isdigit():
        return stem, int(number)
    return name, 0
