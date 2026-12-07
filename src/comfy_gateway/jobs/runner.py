"""Jobs: one execution of a Workflow, from client request to a Job folder with `job.json`.

`Jobs.submit` stores and uploads reference inputs, resolves Params (including
random seeds) through the Mapping, applies them to the graph and queues it in
ComfyUI under a prompt id the gateway chose. `Jobs.wait` follows progress over
ComfyUI's websocket, then copies the outputs into the Job folder
(`outputs/<YYYY-MM-DD>/<job id>/<output name>_<n>.<ext>`) and writes `job.json`.
`job.json` records the Job's `seconds` (wall-clock, from ComfyUI starting it to
its end, or from submission when the start is unknown) and its `cost`: the final
Params that decide how long it takes (duration or frames, width, height, steps).
`Jobs.cancel` only ever touches the prompt of a Job this gateway submitted.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

from comfy_gateway import mapping
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable
from comfy_gateway.config import NO_COMFY_URL, Config
from comfy_gateway.jobs.inputs import InputStore, StoredInput, Uploader
from comfy_gateway.jsonfile import write_json
from comfy_gateway.mapping import MappingError
from comfy_gateway.mapping.schema import MEDIA_TYPES, RANDOM
from comfy_gateway.workflows import WorkflowFolder

JOB_FILE = "job.json"
JOB_LOG = "job.log"
BUNDLED_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
FILE_KEYS = ("images", "gifs", "videos", "video", "audio", "3d", "mesh", "files")
TERMINAL = ("success", "error", "cancelled")
HISTORY_POLL_S = 2.0
LISTEN_TIMEOUT_S = 5.0
_JOB_LOG_LOCK = threading.Lock()
DRAIN_S = 5.0
"""How long a Job the history says is done waits for the websocket to catch up."""
END_MESSAGES = ("execution_success", "execution_error", "execution_interrupted")
COST_PARAMS = ("duration", "frames", "width", "height", "steps")
"""The Params that decide how long a Job takes, when the Workflow has them."""

log = logging.getLogger("comfy_gateway.jobs")


class JobError(ValueError):
    """A request that cannot become a Job (unknown Workflow, bad Params or inputs)."""


@dataclass
class JobOutput:
    name: str
    type: str
    path: Path

    def to_dict(self, folder: Path) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "file": self.path.relative_to(folder).as_posix(),
        }


@dataclass
class Job:
    id: str
    workflow: str
    folder: Path
    params: dict[str, Any]
    seed: int | None
    prompt_id: str
    inputs: dict[str, StoredInput] = field(default_factory=dict[str, StoredInput])
    status: str = "queued"
    """queued, running, success, error or cancelled."""
    progress: float = 0.0
    submitted_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    outputs: list[JobOutput] = field(default_factory=list[JobOutput])
    error: str | None = None

    @property
    def done(self) -> bool:
        return self.status in TERMINAL

    def to_dict(self) -> dict[str, Any]:
        def stamp(t: float | None) -> str | None:
            return datetime.fromtimestamp(t, timezone.utc).isoformat() if t else None

        def span(a: float | None, b: float | None) -> float | None:
            return round(b - a, 3) if a and b else None

        run_s = span(self.started_at, self.finished_at)
        total_s = span(self.submitted_at, self.finished_at)
        return {
            "id": self.id,
            "workflow": self.workflow,
            "status": self.status,
            "prompt_id": self.prompt_id,
            "seed": self.seed,
            "params": self.params,
            "seconds": run_s if run_s is not None else total_s,
            "cost": {name: self.params[name] for name in COST_PARAMS if name in self.params},
            "inputs": {
                name: {"sha256": s.sha256, "source": s.source, "file": s.path.name}
                for name, s in self.inputs.items()
            },
            "outputs": [o.to_dict(self.folder) for o in self.outputs],
            "timings": {
                "submitted_at": stamp(self.submitted_at),
                "started_at": stamp(self.started_at),
                "finished_at": stamp(self.finished_at),
                "queued_s": span(self.submitted_at, self.started_at),
                "run_s": run_s,
                "total_s": total_s,
            },
            "error": self.error,
        }

    def log(self, message: str) -> None:
        """Append a timestamped line to the Job's own `job.log` (and the gateway log)."""
        log.info("job %s: %s", self.id, message)
        # The submitting thread and the websocket listener both log; appends from two
        # threads can overwrite each other (Windows seeks to the end, then writes).
        with _JOB_LOG_LOCK:
            self.folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            with (self.folder / JOB_LOG).open("a", encoding="utf-8") as f:
                f.write(f"{stamp} {message}\n")

    def save(self) -> None:
        write_json(self.folder / JOB_FILE, self.to_dict())


@dataclass(frozen=True)
class Progress:
    job: Job
    value: int
    max: int
    node: str | None


class Jobs:
    """Runs Workflows of one Project folder on its ComfyUI.

    One background thread listens on ComfyUI's websocket under this gateway's
    client id and updates the Jobs it submitted; `close` stops it.
    """

    def __init__(self, config: Config, client: ComfyClient | None = None) -> None:
        if client is None:
            if not config.comfy_url:
                raise ComfyUnavailable(NO_COMFY_URL)
            client = ComfyClient(config.comfy_url)
        self.config = config
        self.client = client
        self.client_id = f"cg-{secrets.token_hex(8)}"
        self.store = InputStore(
            config.inputs_dir,
            (*config.allowed_input_dirs, config.fixtures_dir, BUNDLED_FIXTURES),
        )
        self.uploader = Uploader(client, config.inputs_dir)
        self._jobs: dict[str, Job] = {}
        self._by_prompt: dict[str, Job] = {}
        self._events: dict[str, threading.Event] = {}
        self._ended: dict[str, threading.Event] = {}
        """Set when the websocket says the Job's prompt ended: its progress was all read."""
        self._callbacks: dict[str, Callable[[Progress], None]] = {}
        self._lock = threading.RLock()
        self._listener: _Listener | None = None

    def submit(
        self,
        workflow: str,
        request: dict[str, Any],
        *,
        root: Path | None = None,
        on_progress: Callable[[Progress], None] | None = None,
    ) -> Job:
        """Queue a Job; raises JobError, ComfyUnavailable or ComfyRejected.

        The Job folder goes under `root`, by default the day's folder in `outputs`.
        """
        folder = WorkflowFolder(self.config.workflows_dir / workflow)
        try:
            graph = folder.graph()
            loaded = folder.mapping()
        except MappingError as error:
            if not folder.path.is_dir():
                raise JobError(f"no Workflow {workflow}") from error
            raise JobError(f"Workflow {workflow}: {error}") from error

        inputs: dict[str, StoredInput] = {}
        for name, value in request.items():
            param = loaded.params.get(name)
            if param is None or param.type not in MEDIA_TYPES or value is None:
                continue
            if not isinstance(value, str):
                raise JobError(f"{name}: expected a path, URL or base64 string")
            try:
                inputs[name] = self.store.store(value)
            except ValueError as error:
                raise JobError(f"{name}: {error}") from error
        try:
            # Check the whole request before uploading anything.
            mapping.resolve(loaded, {**request, **{n: s.path.name for n, s in inputs.items()}})
            uploaded = {name: self.uploader.upload(stored) for name, stored in inputs.items()}
            values = mapping.resolve(loaded, {**request, **uploaded})
            # Leaving out an optional image prunes its loader: which inputs may go
            # without it is in ComfyUI's node definitions.
            defs = self.client.object_info() if mapping.unset_media(loaded, values) else None
            prompt = mapping.apply(graph, loaded, values, defs)
        except MappingError as error:
            raise JobError(str(error)) from error

        job_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        day = datetime.now().strftime("%Y-%m-%d")
        job = Job(
            id=job_id,
            workflow=workflow,
            folder=(root or self.config.outputs_dir / day) / job_id,
            params=values,
            seed=_seed(loaded, values),
            prompt_id=str(uuid.uuid4()),  # ComfyUI 0.47 accepts only a canonical UUID
            inputs=inputs,
            submitted_at=time.time(),
        )
        self._listen()  # before submitting, so no progress message is missed
        with self._lock:
            self._jobs[job.id] = job
            self._by_prompt[job.prompt_id] = job
            self._events[job.id] = threading.Event()
            self._ended[job.id] = threading.Event()
            if on_progress is not None:
                self._callbacks[job.id] = on_progress
        try:
            self.client.submit(prompt, client_id=self.client_id, prompt_id=job.prompt_id)
        except BaseException:
            self._forget(job)
            raise
        job.save()
        job.log(
            f"submitted workflow={workflow} prompt_id={job.prompt_id} seed={job.seed} "
            f"params={json.dumps(values, ensure_ascii=False)}"
        )
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def run(
        self,
        workflow: str,
        request: dict[str, Any],
        *,
        root: Path | None = None,
        timeout: float = 600.0,
        on_progress: Callable[[Progress], None] | None = None,
    ) -> Job:
        job = self.submit(workflow, request, root=root, on_progress=on_progress)
        return self.wait(job, timeout=timeout)

    def wait(self, job: Job, *, timeout: float = 600.0) -> Job:
        """Wait until `job` finishes or `timeout` passes; returns it either way.

        Websocket messages say when to look; ComfyUI's history is checked on those
        and every few seconds regardless, so a lost message only costs time.
        """
        deadline = time.monotonic() + timeout
        with self._lock:
            event = self._events.get(job.id) or threading.Event()
        while not job.done:
            if self._check_history(job):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            event.wait(min(HISTORY_POLL_S, remaining))
            event.clear()
        return job

    def cancel(self, job_id: str) -> bool:
        """Cancel a Job this gateway submitted; False when there is no such unfinished Job.

        A queued prompt is deleted from the queue by id; a running one is interrupted by
        id, and only after the queue shows it is the one running. Other prompts are never
        touched.
        """
        job = self.get(job_id)
        if job is None or job.done:
            return False
        running, pending = self.client.queue()
        if job.prompt_id in pending:
            self.client.delete_queued([job.prompt_id])
            job.status, job.finished_at = "cancelled", time.time()
            job.save()
            job.log("cancelled while queued")
            self._forget(job)
            return True
        if job.prompt_id in running:
            self.client.interrupt(job.prompt_id)
            job.log("interrupt requested")
            return True
        return False

    def close(self) -> None:
        """Stop listening to ComfyUI."""
        with self._lock:
            listener, self._listener = self._listener, None
        if listener is not None:
            listener.stop()

    def __enter__(self) -> Jobs:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _listen(self) -> None:
        with self._lock:
            if self._listener is None or not self._listener.is_alive():
                self._listener = _Listener(self.client.websocket_url(self.client_id), self._on)
                self._listener.start()
            listener = self._listener
        listener.connected.wait(LISTEN_TIMEOUT_S)

    def _on(self, message: dict[str, Any]) -> None:
        data: Any = message.get("data")
        if not isinstance(data, dict):
            return
        body = cast(dict[str, Any], data)
        with self._lock:
            job = self._by_prompt.get(str(body.get("prompt_id")))
            if job is None:
                return
            event = self._events.get(job.id)
            ended = self._ended.get(job.id)
            callback = self._callbacks.get(job.id)
        kind = message.get("type")
        if kind == "execution_start" and job.status == "queued":
            job.status, job.started_at = "running", time.time()
            job.log("running")
        elif kind == "progress":
            value, top = int(body.get("value", 0)), int(body.get("max", 1)) or 1
            job.progress = value / top
            job.log(f"progress {value}/{top} node={body.get('node')}")
            if callback is not None:
                node = body.get("node")
                callback(Progress(job, value, top, str(node) if node else None))
        elif kind in END_MESSAGES or (kind == "executing" and body.get("node") is None):
            if ended is not None:
                ended.set()
            if event is not None:
                event.set()

    def _forget(self, job: Job) -> None:
        with self._lock:
            self._by_prompt.pop(job.prompt_id, None)
            self._callbacks.pop(job.id, None)
            self._ended.pop(job.id, None)
            event = self._events.pop(job.id, None)
        if event is not None:
            event.set()

    def _drain(self, job: Job) -> None:
        """Let the websocket deliver the Job's last progress before the Job finishes.

        ComfyUI writes the history before it sends the end message, and the listener
        may still be reading messages sent before both; while it is connected, wait
        (at most DRAIN_S) until it reads the end message.
        """
        with self._lock:
            ended = self._ended.get(job.id)
            listener = self._listener
        if ended is not None and listener is not None and listener.connected.is_set():
            ended.wait(DRAIN_S)

    def _check_history(self, job: Job) -> bool:
        """Finish `job` from ComfyUI's history if its prompt is done."""
        entry = self.client.history(job.prompt_id)
        if entry is None:
            return False
        self._drain(job)
        with self._lock:
            if job.done:
                return True
            status: dict[str, Any] = cast(dict[str, Any], entry.get("status") or {})
            messages: list[Any] = status.get("messages") or []
            pairs = [cast(list[Any], m) for m in messages if isinstance(m, list)]
            events = {
                str(p[0]): cast(dict[str, Any], p[1])
                for p in pairs
                if len(p) == 2 and isinstance(p[1], dict)
            }
            if job.started_at is None and "execution_start" in events:
                job.started_at = _ms(events["execution_start"].get("timestamp")) or time.time()
            job.finished_at = time.time()
            self._collect(job, cast(dict[str, Any], entry.get("outputs") or {}))
            if status.get("status_str") == "success":
                job.status, job.progress = "success", 1.0
            elif "execution_interrupted" in events:
                job.status = "cancelled"
            else:
                failure = events.get("execution_error", {})
                job.status = "error"
                job.error = str(failure.get("exception_message") or "ComfyUI reported an error")
            job.save()
            files = ", ".join(o.path.name for o in job.outputs) or "none"
            error = f" error={job.error}" if job.error else ""
            job.log(f"finished status={job.status} outputs={files}{error}")
        self._forget(job)
        return True

    def _collect(self, job: Job, outputs: dict[str, Any]) -> None:
        loaded = WorkflowFolder(self.config.workflows_dir / job.workflow).mapping()
        job.folder.mkdir(parents=True, exist_ok=True)
        for output in loaded.outputs:
            produced: Any = outputs.get(output.node)
            if not isinstance(produced, dict):
                continue
            files: list[dict[str, Any]] = []
            texts: list[str] = []
            for key, items in cast(dict[str, Any], produced).items():
                for item in cast(list[Any], items) if isinstance(items, list) else []:
                    if key in FILE_KEYS and isinstance(item, dict):
                        files.append(cast(dict[str, Any], item))
                    elif key == "text" and isinstance(item, str):
                        texts.append(item)
            n = 0
            for item in files:
                filename = str(item.get("filename", ""))
                data = self.client.view(
                    filename,
                    subfolder=str(item.get("subfolder") or ""),
                    kind=str(item.get("type") or "output"),
                )
                n += 1
                path = job.folder / f"{output.name}_{n}{Path(filename).suffix.lower()}"
                path.write_bytes(data)
                job.outputs.append(JobOutput(output.name, output.type, path))
            for text in texts:
                n += 1
                path = job.folder / f"{output.name}_{n}.txt"
                path.write_text(text, encoding="utf-8")
                job.outputs.append(JobOutput(output.name, output.type, path))


class _Listener(threading.Thread):
    """Reads ComfyUI's websocket for one client id and hands each JSON message on.

    Reconnects after a drop; reads without limit so ComfyUI never waits on the gateway.
    """

    def __init__(self, url: str, on_message: Callable[[dict[str, Any]], None]) -> None:
        super().__init__(name="cg-comfy-ws", daemon=True)
        self.url = url
        self.on_message = on_message
        self.connected = threading.Event()
        self._stopping = threading.Event()
        self._socket: ClientConnection | None = None

    def run(self) -> None:
        while not self._stopping.is_set():
            try:
                # Keep connect()'s ClientConnection: websockets 16 (Python 3.10) types
                # `__enter__` as returning the base Connection.
                ws = connect(self.url, open_timeout=LISTEN_TIMEOUT_S, max_queue=None)
                with ws:
                    self._socket = ws
                    self.connected.set()
                    for raw in ws:
                        self._dispatch(raw)
            except (OSError, WebSocketException, TimeoutError):
                pass
            finally:
                self._socket = None
                self.connected.clear()
            self._stopping.wait(1.0)

    def _dispatch(self, raw: str | bytes) -> None:
        if not isinstance(raw, str):
            return
        try:
            message: Any = json.loads(raw)
        except ValueError:
            return
        if isinstance(message, dict):
            self.on_message(cast(dict[str, Any], message))

    def stop(self) -> None:
        self._stopping.set()
        socket = self._socket
        if socket is not None:
            socket.close()
        self.join(timeout=5)


def _seed(loaded: mapping.Mapping, values: dict[str, Any]) -> int | None:
    """The resolved seed: the `seed` Param, else the first Param defaulting to random."""
    names = ["seed"] + [n for n, p in loaded.params.items() if p.default == RANDOM]
    for name in names:
        value = values.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _ms(value: Any) -> float | None:
    return value / 1000 if isinstance(value, (int, float)) and value else None
