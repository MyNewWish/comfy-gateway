"""A fake ComfyUI server for tests.

Run it as a process (that is how `COMFY_LAUNCHER` starts it)::

    python tests/fakes/comfy.py --port 8188 --root <folder>

It replays recorded node definitions and system stats from `recorded/`, lists
model files actually present under `<root>/models/<folder>`, accepts prompts and
"executes" them (progress over the websocket, small PNG/FLAC outputs whose bytes
depend on the seed and dimensions on the workflow's width/height), serves
`/view`, stores uploads under `<root>/input`, and handles interrupts, queue
deletes and ComfyUI-Manager's reboot (which re-launches the process).

Every request (except `/__fake__/*`) is appended to `<root>/fake_requests.jsonl`
so tests can observe what the gateway sent, across reboots. `POST /__fake__/config`
sets behaviour: `{"stall": true}` makes every request hang (a busy ComfyUI);
`{"exec_delay": 0.5}` slows execution per node; `{"manager": false}` removes
ComfyUI-Manager (its reboot route 404s); `{"paused": true}` keeps prompts queued;
`{"oom_above": <pixels>}` makes a prompt larger than that (width x height) fail as
out of memory, the way ComfyUI reports a torch.OutOfMemoryError.
Settings last until the process restarts.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

RECORDED = Path(__file__).parent / "recorded"
OUTPUT_IMAGE_NODES = {"SaveImage": "output", "PreviewImage": "temp"}
OUTPUT_AUDIO_NODES = {"SaveAudio"}
OUTPUT_VIDEO_NODES = {"SaveVideo"}
OUTPUT_TEXT_NODES = {"PreviewAny"}
REQUEST_LOG = "fake_requests.jsonl"
PID_FILE = "fake_comfy.pid"
CUSTOM_NODES_DIR = "custom_nodes"
"""Node packs under `<root>/custom_nodes/`; their classes are known after a (re)start."""
TEMPLATES_DIR = "templates"
"""Official templates under `<root>/templates/`, served at `/templates/<name>.json`."""


@dataclass
class FakeState:
    root: Path
    argv: list[str]
    object_info: dict[str, Any]
    system_stats: dict[str, Any]
    folders: list[str]
    loader_fields: dict[str, str]
    stall: bool = False
    exec_delay: float = 0.0
    manager: bool = True
    """ComfyUI-Manager is installed: its reboot route answers."""
    paused: bool = False
    """Prompts stay queued (someone else's work waiting) until unpaused."""
    oom_above: int = 0
    """Prompts with more pixels than this run out of memory (0: never)."""
    counter: int = 0
    queue: list[dict[str, Any]] = field(default_factory=list)
    running: dict[str, Any] | None = None
    history: dict[str, Any] = field(default_factory=dict)
    interrupted: set[str] = field(default_factory=set)
    sockets: dict[str, list[web.WebSocketResponse]] = field(default_factory=dict)
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)

    def files(self, folder: str) -> list[str]:
        base = self.root / ("input" if folder == "input" else f"models/{folder}")
        if not base.is_dir():
            return []
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())

    def node_info(self) -> dict[str, Any]:
        info = json.loads(json.dumps(self.object_info))
        for key, folder in self.loader_fields.items():
            cls, _, name = key.partition(".")
            spec = info.get(cls, {}).get("input", {}).get("required", {}).get(name)
            if spec is not None:
                spec[0] = self.files(folder)
        return info

    async def broadcast(self, client_id: str | None, message: dict[str, Any]) -> None:
        targets = self.sockets.get(client_id or "", []) if client_id else []
        for ws in list(targets):
            with contextlib.suppress(ConnectionError, RuntimeError):
                await ws.send_json(message)


def build_app(root: Path, argv: list[str] | None = None) -> web.Application:
    models = json.loads((RECORDED / "models.json").read_text())
    node_classes = json.loads((RECORDED / "object_info.json").read_text())
    node_classes.update(_custom_nodes(root / CUSTOM_NODES_DIR))
    state = FakeState(
        root=root,
        argv=argv or [],
        object_info=node_classes,
        system_stats=json.loads((RECORDED / "system_stats.json").read_text()),
        folders=models["folders"],
        loader_fields=models["loader_fields"],
    )
    for sub in ("input", "output", "temp"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    app = web.Application(middlewares=[_record_and_stall(state)], client_max_size=1024**3)
    app["state"] = state
    routes = web.RouteTableDef()

    @routes.get("/system_stats")
    async def system_stats(_: web.Request) -> web.Response:
        return web.json_response(state.system_stats)

    @routes.get("/object_info")
    async def object_info(_: web.Request) -> web.Response:
        return web.json_response(state.node_info())

    @routes.get("/object_info/{cls}")
    async def object_info_one(request: web.Request) -> web.Response:
        cls = request.match_info["cls"]
        info = state.node_info()
        return web.json_response({cls: info[cls]} if cls in info else {})

    @routes.get("/models")
    async def model_folders(_: web.Request) -> web.Response:
        return web.json_response(state.folders)

    @routes.get("/models/{folder}")
    async def model_files(request: web.Request) -> web.Response:
        folder = request.match_info["folder"]
        if folder not in state.folders:
            raise web.HTTPNotFound()
        return web.json_response(state.files(folder))

    @routes.get("/internal/folder_paths")
    async def folder_paths(_: web.Request) -> web.Response:
        paths = {folder: [str(root / "models" / folder)] for folder in state.folders}
        paths[CUSTOM_NODES_DIR] = [str(root / CUSTOM_NODES_DIR)]
        return web.json_response(paths)

    @routes.get("/embeddings")
    async def embeddings(_: web.Request) -> web.Response:
        return web.json_response([])

    @routes.get("/queue")
    async def get_queue(_: web.Request) -> web.Response:
        def entry(item: dict[str, Any]) -> list[Any]:
            return [
                item["number"],
                item["prompt_id"],
                item["prompt"],
                {"client_id": item["client_id"]},
                [],
            ]

        running = [entry(state.running)] if state.running else []
        return web.json_response(
            {"queue_running": running, "queue_pending": [entry(i) for i in state.queue]}
        )

    @routes.post("/queue")
    async def edit_queue(request: web.Request) -> web.Response:
        body = await request.json()
        if body.get("clear"):
            state.queue.clear()
        delete = set(body.get("delete", []))
        state.queue[:] = [i for i in state.queue if i["prompt_id"] not in delete]
        return web.Response(status=200)

    @routes.get("/prompt")
    async def prompt_info(_: web.Request) -> web.Response:
        remaining = len(state.queue) + (1 if state.running else 0)
        return web.json_response({"exec_info": {"queue_remaining": remaining}})

    @routes.post("/prompt")
    async def submit(request: web.Request) -> web.Response:
        body = await request.json()
        prompt: dict[str, Any] = body.get("prompt") or {}
        info = state.object_info
        for node_id, node in prompt.items():
            cls = node.get("class_type")
            if cls not in info:
                return web.json_response(
                    {
                        "error": {
                            "type": "invalid_prompt",
                            "message": f"Cannot execute because node {cls} does not exist.",
                            "details": f"Node ID '#{node_id}'",
                            "extra_info": {},
                        },
                        "node_errors": {},
                    },
                    status=400,
                )
        if not any(node.get("class_type") in _output_classes(info) for node in prompt.values()):
            return web.json_response(
                {
                    "error": {
                        "type": "prompt_no_outputs",
                        "message": "Prompt has no outputs",
                        "details": "",
                        "extra_info": {},
                    },
                    "node_errors": {},
                },
                status=400,
            )
        prompt_id = body.get("prompt_id") or str(uuid.uuid4())
        if not _canonical_uuid(prompt_id):
            # What ComfyUI 0.47 replies (recorded from a real one).
            return web.json_response(
                {
                    "error": {
                        "type": "invalid_prompt_id",
                        "message": "prompt_id must be a valid UUID",
                        "details": "prompt_id must be a UUID string in canonical lowercase "
                        "hyphenated form; omit it to let the server generate one",
                        "extra_info": {},
                    },
                    "node_errors": {},
                },
                status=400,
            )
        item = {
            "prompt_id": prompt_id,
            "number": state.counter,
            "prompt": prompt,
            "client_id": body.get("client_id"),
        }
        state.counter += 1
        state.queue.append(item)
        state.wakeup.set()
        return web.json_response(
            {"prompt_id": prompt_id, "number": item["number"], "node_errors": {}}
        )

    @routes.get("/templates/{name}")
    async def template(request: web.Request) -> web.StreamResponse:
        base = (root / TEMPLATES_DIR).resolve()
        path = (base / request.match_info["name"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    @routes.get("/history")
    async def history(_: web.Request) -> web.Response:
        return web.json_response(state.history)

    @routes.get("/history/{prompt_id}")
    async def history_one(request: web.Request) -> web.Response:
        prompt_id = request.match_info["prompt_id"]
        entry = state.history.get(prompt_id)
        return web.json_response({prompt_id: entry} if entry else {})

    @routes.post("/interrupt")
    async def interrupt(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        target = body.get("prompt_id") if isinstance(body, dict) else None
        if state.running and (target is None or target == state.running["prompt_id"]):
            state.interrupted.add(state.running["prompt_id"])
        return web.Response(status=200)

    @routes.post("/free")
    async def free(_: web.Request) -> web.Response:
        return web.Response(status=200)

    @routes.get("/view")
    async def view(request: web.Request) -> web.StreamResponse:
        kind = request.query.get("type", "output")
        if kind not in ("output", "input", "temp"):
            raise web.HTTPBadRequest()
        base = (root / kind).resolve()
        path = (base / request.query.get("subfolder", "") / request.query["filename"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    @routes.post("/upload/image")
    async def upload(request: web.Request) -> web.Response:
        form = await request.post()
        image = form["image"]
        if not isinstance(image, web.FileField):
            raise web.HTTPBadRequest()
        kind = str(form.get("type", "input"))
        subfolder = str(form.get("subfolder", ""))
        overwrite = str(form.get("overwrite", "false")).lower() == "true"
        folder = root / kind / subfolder
        folder.mkdir(parents=True, exist_ok=True)
        data = image.file.read()
        name = image.filename
        path = folder / name
        # ComfyUI keeps an identical file under its name, else picks "name (n).ext".
        if path.exists() and not overwrite and path.read_bytes() != data:
            stem, suffix, n = path.stem, path.suffix, 1
            while (folder / f"{stem} ({n}){suffix}").exists():
                n += 1
            name = f"{stem} ({n}){suffix}"
            path = folder / name
        path.write_bytes(data)
        return web.json_response({"name": name, "subfolder": subfolder, "type": kind})

    async def reboot(_: web.Request) -> web.Response:
        if not state.manager:
            raise web.HTTPNotFound()
        asyncio.get_running_loop().call_later(0.2, _relaunch, state)
        return web.Response(status=200)

    async def manager_version(_: web.Request) -> web.Response:
        if not state.manager:
            raise web.HTTPNotFound()
        return web.Response(text="V3.0")

    routes.get("/manager/version")(manager_version)
    routes.get("/api/manager/version")(manager_version)
    routes.post("/manager/reboot")(reboot)
    routes.get("/manager/reboot")(reboot)
    routes.post("/api/manager/reboot")(reboot)
    routes.get("/api/manager/reboot")(reboot)

    @routes.get("/ws")
    async def websocket(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        client_id = request.query.get("clientId") or uuid.uuid4().hex
        state.sockets.setdefault(client_id, []).append(ws)
        remaining = len(state.queue) + (1 if state.running else 0)
        await ws.send_json(
            {
                "type": "status",
                "data": {"status": {"exec_info": {"queue_remaining": remaining}}, "sid": client_id},
            }
        )
        async for msg in ws:
            if msg.type == WSMsgType.ERROR:
                break
        state.sockets[client_id].remove(ws)
        return ws

    @routes.post("/__fake__/config")
    async def configure(request: web.Request) -> web.Response:
        body = await request.json()
        state.stall = bool(body.get("stall", state.stall))
        state.exec_delay = float(body.get("exec_delay", state.exec_delay))
        state.manager = bool(body.get("manager", state.manager))
        state.paused = bool(body.get("paused", state.paused))
        state.oom_above = int(body.get("oom_above", state.oom_above))
        if not state.paused:
            state.wakeup.set()
        return web.json_response(
            {
                "stall": state.stall,
                "exec_delay": state.exec_delay,
                "manager": state.manager,
                "paused": state.paused,
                "oom_above": state.oom_above,
            }
        )

    @routes.get("/__fake__/requests")
    async def recorded(_: web.Request) -> web.Response:
        log = root / REQUEST_LOG
        lines = log.read_text().splitlines() if log.exists() else []
        return web.json_response([json.loads(line) for line in lines])

    app.add_routes(routes)

    async def start_worker(app: web.Application) -> None:
        app["worker"] = asyncio.create_task(_worker(state))

    async def stop_worker(app: web.Application) -> None:
        app["worker"].cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await app["worker"]
        for sockets in state.sockets.values():
            for ws in sockets:
                await ws.close()

    app.on_startup.append(start_worker)
    app.on_shutdown.append(stop_worker)
    return app


_MAPPINGS = re.compile(r"NODE_CLASS_MAPPINGS\s*=\s*\{(.*?)\}", re.DOTALL)
_MAPPING_KEY = re.compile(r"""["']([^"']+)["']\s*:""")


def _custom_nodes(folder: Path) -> dict[str, Any]:
    """Node classes of the packs in `custom_nodes/`, read (never run) at startup like ComfyUI.

    Each `NODE_CLASS_MAPPINGS = {"Name": ...}` key becomes an IMAGE -> IMAGE node.
    Folders ending in `.disabled` or starting with `.` are skipped, as ComfyUI does.
    """
    classes: dict[str, Any] = {}
    if not folder.is_dir():
        return classes
    for pack in sorted(p for p in folder.iterdir() if p.is_dir()):
        if pack.name.startswith(".") or pack.name.endswith(".disabled"):
            continue
        for source in sorted(pack.rglob("*.py")):
            for block in _MAPPINGS.findall(source.read_text(encoding="utf-8", errors="replace")):
                for name in _MAPPING_KEY.findall(block):
                    classes[name] = {
                        "input": {"required": {"image": ["IMAGE"]}},
                        "input_order": {"required": ["image"]},
                        "output": ["IMAGE"],
                        "output_is_list": [False],
                        "output_name": ["IMAGE"],
                        "name": name,
                        "display_name": name,
                        "description": "",
                        "python_module": f"custom_nodes.{pack.name}",
                        "category": "custom",
                        "output_node": False,
                    }
    return classes


def _canonical_uuid(value: Any) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _output_classes(info: dict[str, Any]) -> set[str]:
    return {cls for cls, spec in info.items() if spec.get("output_node")}


def _record_and_stall(state: FakeState) -> Any:
    @web.middleware
    async def middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.path.startswith("/__fake__/"):
            return await handler(request)
        entry: dict[str, Any] = {
            "method": request.method,
            "path": request.path,
            "query": dict(request.query),
            "time": time.time(),
        }
        if request.content_type == "application/json" and request.can_read_body:
            with contextlib.suppress(ValueError):
                entry["json"] = await request.json()
        elif request.content_type.startswith("multipart/"):
            entry["multipart"] = True
        with (state.root / REQUEST_LOG).open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        if state.stall:
            await asyncio.sleep(3600)
        return await handler(request)

    return middleware


async def _worker(state: FakeState) -> None:
    while True:
        if not state.queue or state.paused:
            state.wakeup.clear()
            await state.wakeup.wait()
            continue
        item = state.queue.pop(0)
        state.running = item
        try:
            await _execute(state, item)
        finally:
            state.running = None


async def _execute(state: FakeState, item: dict[str, Any]) -> None:
    prompt_id, client_id, prompt = item["prompt_id"], item["client_id"], item["prompt"]
    started = int(time.time() * 1000)
    messages: list[list[Any]] = [
        ["execution_start", {"prompt_id": prompt_id, "timestamp": started}]
    ]
    await state.broadcast(client_id, {"type": "execution_start", "data": messages[0][1]})
    outputs: dict[str, Any] = {}
    width, height, batch = _dimensions(prompt)
    seed_key = _seed_key(prompt)
    seconds = _seconds(prompt)
    if state.oom_above and width * height > state.oom_above:
        node_id = next(iter(prompt))
        data = {
            "prompt_id": prompt_id,
            "node_id": node_id,
            "node_type": prompt[node_id]["class_type"],
            "executed": [],
            "exception_message": "Allocation on device 0 would exceed allowed memory. "
            "(out of memory)",
            "exception_type": "torch.OutOfMemoryError",
            "traceback": [],
        }
        messages.append(["execution_error", data])
        await state.broadcast(client_id, {"type": "execution_error", "data": data})
        state.history[prompt_id] = _history_entry(item, outputs, messages, "error")
        return
    for node_id, node in prompt.items():
        if prompt_id in state.interrupted:
            data = {
                "prompt_id": prompt_id,
                "node_id": node_id,
                "node_type": node["class_type"],
                "executed": list(outputs),
            }
            messages.append(["execution_interrupted", data])
            await state.broadcast(client_id, {"type": "execution_interrupted", "data": data})
            state.history[prompt_id] = _history_entry(item, outputs, messages, "error")
            return
        await state.broadcast(
            client_id,
            {
                "type": "executing",
                "data": {"node": node_id, "display_node": node_id, "prompt_id": prompt_id},
            },
        )
        steps = min(int(node["inputs"].get("steps", 1)), 3) if "steps" in node["inputs"] else 0
        for step in range(1, steps + 1):
            await state.broadcast(
                client_id,
                {
                    "type": "progress",
                    "data": {"value": step, "max": steps, "prompt_id": prompt_id, "node": node_id},
                },
            )
        if state.exec_delay:
            await asyncio.sleep(state.exec_delay)
        output = _make_output(state, node, width, height, batch, seed_key, seconds, prompt)
        if output:
            outputs[node_id] = output
            await state.broadcast(
                client_id,
                {
                    "type": "executed",
                    "data": {
                        "node": node_id,
                        "display_node": node_id,
                        "output": output,
                        "prompt_id": prompt_id,
                    },
                },
            )
    messages.append(
        ["execution_success", {"prompt_id": prompt_id, "timestamp": int(time.time() * 1000)}]
    )
    state.history[prompt_id] = _history_entry(item, outputs, messages, "success")
    await state.broadcast(
        client_id, {"type": "executing", "data": {"node": None, "prompt_id": prompt_id}}
    )
    await state.broadcast(client_id, {"type": "execution_success", "data": messages[-1][1]})


def _history_entry(
    item: dict[str, Any], outputs: dict[str, Any], messages: list[list[Any]], status: str
) -> dict[str, Any]:
    return {
        "prompt": [
            item["number"],
            item["prompt_id"],
            item["prompt"],
            {"client_id": item["client_id"]},
            list(outputs),
        ],
        "outputs": outputs,
        "status": {"status_str": status, "completed": status == "success", "messages": messages},
        "meta": {node: {"node_id": node, "display_node": node} for node in outputs},
    }


def _dimensions(prompt: dict[str, Any]) -> tuple[int, int, int]:
    for node in prompt.values():
        inputs = node.get("inputs", {})
        width, height = inputs.get("width"), inputs.get("height")
        if isinstance(width, int) and isinstance(height, int):
            # Video latents (Wan, LTX) count frames in `length`; others in `batch_size`.
            batch = inputs.get("length", inputs.get("batch_size", 1))
            return width, height, batch if isinstance(batch, int) else 1
    return 64, 64, 1


def _seed_key(prompt: dict[str, Any]) -> str:
    """What makes outputs differ: every seed and text input in the prompt."""
    parts = [
        f"{node_id}.{name}={value}"
        for node_id, node in sorted(prompt.items())
        for name, value in sorted(node.get("inputs", {}).items())
        if name in ("seed", "noise_seed", "text") and not isinstance(value, list)
    ]
    return "|".join(parts)


def _seconds(prompt: dict[str, Any]) -> float:
    """Audio length: the first `seconds` input in the prompt, else 1 second.

    A `seconds` linked to another node's output (MiniMax Music-3's latent takes the length the
    text encoder planned) is that node's literal `max_duration`: the fake's songs fill their cap.
    """

    def number(value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    for node in prompt.values():
        value = node.get("inputs", {}).get("seconds")
        if isinstance(value, list) and value and str(value[0]) in prompt:
            value = prompt[str(value[0])].get("inputs", {}).get("max_duration")
        seconds = number(value)
        if seconds is not None:
            return seconds
    return 1.0


def _make_output(
    state: FakeState,
    node: dict[str, Any],
    width: int,
    height: int,
    batch: int,
    seed_key: str,
    seconds: float = 1.0,
    prompt: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    cls = node["class_type"]
    if cls in OUTPUT_IMAGE_NODES:
        kind = OUTPUT_IMAGE_NODES[cls]
        prefix = str(node["inputs"].get("filename_prefix", "ComfyUI"))
        images = []
        for index in range(batch):
            name, subfolder, path = _next_file(state.root / kind, prefix, "png")
            path.write_bytes(_png(width, height, f"{seed_key}#{index}"))
            images.append({"filename": name, "subfolder": subfolder, "type": kind})
        return {"images": images}
    if cls in OUTPUT_AUDIO_NODES:
        prefix = str(node["inputs"].get("filename_prefix", "audio/ComfyUI"))
        name, subfolder, path = _next_file(state.root / "output", prefix, "flac")
        path.write_bytes(_flac(seconds, seed_key))
        return {"audio": [{"filename": name, "subfolder": subfolder, "type": "output"}]}
    if cls in OUTPUT_VIDEO_NODES:
        # Like ComfyUI's SaveVideo: the file is listed under "images", flagged animated.
        prefix = str(node["inputs"].get("filename_prefix", "video/ComfyUI"))
        name, subfolder, path = _next_file(state.root / "output", prefix, "mp4")
        fps = _fps(prompt or {})
        path.write_bytes(_mp4(width, height, batch / fps, seed_key))
        return {
            "images": [{"filename": name, "subfolder": subfolder, "type": "output"}],
            "animated": [True],
        }
    if cls in OUTPUT_TEXT_NODES:
        return {"text": [f"caption: {_linked_text(prompt or {}, node)} [{seed_key}]"]}
    return None


def _fps(prompt: dict[str, Any]) -> float:
    """Frames per second: the first literal `fps` input, else 8."""
    for node in prompt.values():
        value = node.get("inputs", {}).get("fps")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return 8.0


def _linked_text(prompt: dict[str, Any], node: dict[str, Any]) -> str:
    """The literal string a text-output node's `source` links to (a String node's value)."""
    source = node.get("inputs", {}).get("source")
    if isinstance(source, list) and source:
        inputs = prompt.get(str(source[0]), {}).get("inputs", {})
        for key in ("value", "text"):
            if isinstance(inputs.get(key), str):
                return inputs[key]
    return str(source)


def _mp4(width: int, height: int, seconds: float, key: str) -> bytes:
    """An MP4 with only the boxes readers need: size in `tkhd`, duration in `mvhd`."""

    def box(name: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + name + payload

    timescale = 1000
    mvhd = bytes(12) + struct.pack(">II", timescale, round(seconds * timescale)) + bytes(80)
    tkhd = bytes(76) + struct.pack(">II", width << 16, height << 16)
    ftyp = box(b"ftyp", b"isom" + bytes(4) + b"isomiso2mp41")
    moov = box(b"moov", box(b"mvhd", mvhd) + box(b"trak", box(b"tkhd", tkhd)))
    return ftyp + moov + box(b"mdat", hashlib.sha256(key.encode()).digest())


def _next_file(base: Path, prefix: str, ext: str) -> tuple[str, str, Path]:
    subfolder, _, stem = prefix.rpartition("/")
    folder = base / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"{stem}_{n:05}_.{ext}").exists():
        n += 1
    name = f"{stem}_{n:05}_.{ext}"
    return name, subfolder, folder / name


def _flac(seconds: float, key: str) -> bytes:
    """A FLAC header whose STREAMINFO says `seconds` at 44.1 kHz, plus bytes that depend on `key`.

    There are no audio frames; readers of the header see the right length.
    """
    rate, channels, bits = 44100, 2, 16
    samples = round(seconds * rate)
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | samples
    info = struct.pack(">HH", 4096, 4096) + bytes(6) + packed.to_bytes(8, "big")
    info += hashlib.md5(key.encode()).digest()
    streaminfo = bytes([0]) + len(info).to_bytes(3, "big") + info
    padding = hashlib.sha256(key.encode()).digest()
    last = bytes([0x81]) + len(padding).to_bytes(3, "big") + padding
    return b"fLaC" + streaminfo + last


def _png(width: int, height: int, key: str) -> bytes:
    """A solid-colour RGB PNG whose colour depends on `key`."""
    r, g, b = hashlib.sha256(key.encode()).digest()[:3]
    row = b"\x00" + bytes((r, g, b)) * width
    raw = zlib.compress(row * height, 9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def _relaunch(state: FakeState) -> None:
    """What ComfyUI-Manager's reboot does: start a fresh process, then exit this one."""
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *state.argv])
    os._exit(0)


def main(argv: list[str] | None = None) -> None:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="fake ComfyUI")
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--startup-delay", type=float, default=0.0)
    args = parser.parse_args(args_list)
    root: Path = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / PID_FILE).write_text(str(os.getpid()))
    if args.startup_delay:
        time.sleep(args.startup_delay)
    _wait_for_port(args.listen, args.port)
    # Like ComfyUI's console, so tests can see it was captured.
    print(f"To see the GUI go to: http://{args.listen}:{args.port}", flush=True)
    web.run_app(build_app(root, args_list), host=args.listen, port=args.port, print=None)


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> None:
    """After a reboot the previous process may still hold the port for a moment.

    Probe the way the server binds (aiohttp sets SO_REUSEADDR off Windows): on
    Linux a plain bind fails while the old connections sit in TIME_WAIT for a
    minute, long after the old process let go. On Windows SO_REUSEADDR would
    let the probe bind over a port still listening, so it stays off there.
    """
    deadline = time.monotonic() + timeout
    while True:
        with socket.socket() as probe:
            if sys.platform != "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise
        time.sleep(0.05)


if __name__ == "__main__":
    main()
