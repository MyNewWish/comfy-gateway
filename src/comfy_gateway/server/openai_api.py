"""The OpenAI-compatible routes: each request becomes one or more Jobs.

- `model` names the Workflow; `GET /v1/models` lists the served ones.
- Body fields OpenAI defines for a route are translated (`prompt`/`input` to the
  `prompt` Param, `size` to `width`/`height`, `seconds` to `duration`, uploaded
  images to the image Params in order); any other field is passed as a Param of
  that name, so `seed`, `steps`, `duration`, ... work as extra body fields.
- `n` sets a `batch_size` Param when the Workflow has one, else runs n Jobs with
  seeds seed, seed+1, ...
- Images, speech and chat block until the Jobs finish (10 minutes); videos are
  async (`POST /v1/videos`, then `GET /v1/videos/{id}` and `/content`).
- Beyond OpenAI's fields: `GET /v1/models/{model}` adds the Workflow's Params (JSON
  schema), outputs and `prompt_guide`; image, video and chat responses add the
  resolved `seed` of the (first) Job, speech the `X-Seed` header.
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import time
from typing import Any, cast

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.datastructures import UploadFile

from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.jobs import Job, JobError, JobOutput
from comfy_gateway.server.gateway import Gateway, ServedWorkflow

BLOCKING_TIMEOUT_S = 600.0
SEED_HEADER = "X-Seed"
"""The resolved seed of `/v1/audio/speech`, whose body is the audio itself."""
MAX_N = 16

IMAGE_FIELDS = {
    "model",
    "prompt",
    "n",
    "size",
    "response_format",
    "quality",
    "style",
    "user",
    "background",
    "moderation",
    "output_format",
    "output_compression",
    "partial_images",
    "stream",
    "input_fidelity",
    "image",
    "image[]",
    "mask",
}
SPEECH_FIELDS = {"model", "input", "voice", "response_format", "speed", "instructions"}
VIDEO_FIELDS = {"model", "prompt", "seconds", "size", "input_reference"}
CHAT_FIELDS = {
    "model",
    "messages",
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "user",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "logprobs",
    "top_logprobs",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "stream_options",
    "metadata",
    "store",
    "reasoning_effort",
    "modalities",
}
VIDEO_STATUS = {
    "queued": "queued",
    "running": "in_progress",
    "success": "completed",
    "error": "failed",
    "cancelled": "failed",
}


class ApiError(Exception):
    """An OpenAI-style error response."""

    def __init__(
        self, status: int, message: str, *, kind: str = "invalid_request_error", code: str = ""
    ) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.code = code or None
        self.param: str | None = None

    def response(self) -> JSONResponse:
        error = {"message": str(self), "type": self.kind, "param": self.param, "code": self.code}
        return JSONResponse({"error": error}, status_code=self.status)


def error_response(error: Exception) -> JSONResponse:
    """The HTTP answer for an error raised while serving a request."""
    if isinstance(error, ApiError):
        return error.response()
    if isinstance(error, JobError):
        return ApiError(400, str(error)).response()
    if isinstance(error, ComfyUnavailable):
        return ApiError(503, f"ComfyUI is not reachable: {error}", kind="server_error").response()
    if isinstance(error, ComfyRejected):
        return ApiError(502, f"ComfyUI refused the job: {error}", kind="server_error").response()
    raise error


def router(gateway: Gateway) -> APIRouter:
    api = APIRouter(prefix="/v1")

    def served(model: Any, output: str) -> ServedWorkflow:
        if not gateway.ready:
            raise ComfyUnavailable("ComfyUI is starting or down")
        if not isinstance(model, str) or not model:
            raise ApiError(400, "model is required (a Workflow id from /v1/models)")
        workflow = gateway.workflow(model)
        if workflow is None:
            raise ApiError(404, f"the model {model} does not exist", code="model_not_found")
        if not workflow.outputs_of(output):
            raise ApiError(400, f"the model {model} does not produce {output}")
        return workflow

    @api.get("/models")
    async def list_models() -> Any:
        if not gateway.ready:
            raise ComfyUnavailable("ComfyUI is starting or down")
        data = [
            {
                "id": w.id,
                "object": "model",
                "created": int(w.folder.path.stat().st_mtime),
                "owned_by": "comfy-gateway",
                "kind": w.mapping.kind,
                "untested": w.untested,
            }
            for w in gateway.workflows.values()
        ]
        return {"object": "list", "data": data}

    @api.get("/models/{model}")
    async def get_model(model: str) -> Any:
        listed = await list_models()
        found = [m for m in listed["data"] if m["id"] == model]
        if not found:
            raise ApiError(404, f"the model {model} does not exist", code="model_not_found")
        workflow = gateway.workflows[model]
        return {**found[0], **workflow.describe()}

    @api.post("/images/generations")
    async def generations(request: Request) -> Any:
        fields, files = await read_body(request)
        workflow = served(fields.get("model"), "image")
        params = image_params(workflow, fields, files)
        jobs = await run_n(gateway, workflow, params, image_count(fields.get("n")))
        return images_response(request, gateway, jobs, fields.get("response_format"))

    @api.post("/images/edits")
    async def edits(request: Request) -> Any:
        fields, files = await read_body(request)
        workflow = served(fields.get("model"), "image")
        if not workflow.params_of("image"):
            raise ApiError(400, f"the model {workflow.id} takes no input images")
        params = image_params(workflow, fields, files)
        jobs = await run_n(gateway, workflow, params, image_count(fields.get("n")))
        return images_response(request, gateway, jobs, fields.get("response_format"))

    @api.post("/audio/speech")
    async def speech(request: Request) -> Response:
        fields, _ = await read_body(request)
        workflow = served(fields.get("model"), "audio")
        params = extra_params(workflow, fields, SPEECH_FIELDS)
        set_if_param(workflow, params, "prompt", fields.get("input"))
        set_if_param(workflow, params, "voice", fields.get("voice"))
        set_if_param(workflow, params, "speed", fields.get("speed"))
        (job,) = await run_n(gateway, workflow, params, 1)
        output = first_output(job, "audio")
        media = mimetypes.guess_type(output.path.name)[0] or "application/octet-stream"
        headers = {SEED_HEADER: str(job.seed)} if job.seed is not None else None
        return Response(output.path.read_bytes(), media_type=media, headers=headers)

    @api.post("/videos")
    async def create_video(request: Request) -> Any:
        fields, files = await read_body(request)
        workflow = served(fields.get("model"), "video")
        params = extra_params(workflow, fields, VIDEO_FIELDS)
        set_if_param(workflow, params, "prompt", fields.get("prompt"))
        apply_size(workflow, params, fields.get("size"))
        seconds = fields.get("seconds")
        if seconds is not None:
            set_if_param(workflow, params, "duration", number(seconds, "seconds"))
        references = files.get("input_reference", [])
        attach_images(workflow, params, references)
        job = await asyncio.to_thread(gateway.jobs.submit, workflow.id, params)
        return video_object(job, fields)

    @api.get("/videos/{video_id}")
    async def get_video(video_id: str) -> Any:
        return video_object(video_job(gateway, video_id), {})

    @api.get("/videos/{video_id}/content")
    async def video_content(video_id: str, variant: str = "video") -> Any:
        job = video_job(gateway, video_id)
        if variant != "video":
            raise ApiError(400, f"variant {variant} is not available; only video")
        if job.status != "success":
            raise ApiError(409, f"video {video_id} is {VIDEO_STATUS[job.status]}")
        return FileResponse(first_output(job, "video").path)

    @api.post("/chat/completions")
    async def chat(request: Request) -> Any:
        fields, _ = await read_body(request)
        workflow = served(fields.get("model"), "text")
        if fields.get("stream"):
            raise ApiError(400, "stream is not supported; send stream=false")
        params = extra_params(workflow, fields, CHAT_FIELDS)
        text, images = chat_inputs(fields.get("messages"))
        set_if_param(workflow, params, "prompt", text or None)
        if fields.get("seed") is not None:
            set_if_param(workflow, params, "seed", fields["seed"])
        attach_images(workflow, params, images)
        (job,) = await run_n(gateway, workflow, params, 1)
        content = "\n".join(
            o.path.read_text(encoding="utf-8") for o in job.outputs if o.type == "text"
        )
        return {
            "id": f"chatcmpl-{job.id}",
            "object": "chat.completion",
            "created": int(job.submitted_at),
            "model": workflow.id,
            "seed": job.seed,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return api


async def read_body(request: Request) -> tuple[dict[str, Any], dict[str, list[bytes]]]:
    """JSON or form fields, and uploaded files by field name (`image[]` counts as `image`)."""
    content_type = request.headers.get("content-type", "")
    if content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form()
        fields: dict[str, Any] = {}
        files: dict[str, list[bytes]] = {}
        for key, value in form.multi_items():
            name = key.removesuffix("[]")
            if isinstance(value, UploadFile):
                files.setdefault(name, []).append(await value.read())
            else:
                fields[name] = value
        return fields, files
    try:
        body: Any = json.loads(await request.body() or b"{}")
    except ValueError as error:
        raise ApiError(400, f"the body is not JSON: {error}") from error
    if not isinstance(body, dict):
        raise ApiError(400, "the body must be a JSON object")
    return cast(dict[str, Any], body), {}


def extra_params(
    workflow: ServedWorkflow, fields: dict[str, Any], known: set[str]
) -> dict[str, Any]:
    """Fields OpenAI does not define for the route, as Params (form strings coerced)."""
    params: dict[str, Any] = {}
    for name, value in fields.items():
        if name in known:
            continue
        param = workflow.mapping.params.get(name)
        if param is None:
            error = ApiError(400, f"unknown parameter {name} for model {workflow.id}")
            error.param = name
            raise error
        params[name] = coerce(value, param.type) if isinstance(value, str) else value
    return params


def coerce(value: str, kind: str) -> Any:
    """A form field's text as the Param type (JSON bodies keep their types)."""
    text = value.strip()
    if kind in ("int", "number"):
        for parse in (int, float):
            try:
                return parse(text)
            except ValueError:
                continue
        return value
    if kind == "bool" and text.lower() in ("true", "false", "1", "0"):
        return text.lower() in ("true", "1")
    return value


def set_if_param(workflow: ServedWorkflow, params: dict[str, Any], name: str, value: Any) -> None:
    if value is not None and name in workflow.mapping.params and name not in params:
        param = workflow.mapping.params[name]
        params[name] = coerce(value, param.type) if isinstance(value, str) else value


def apply_size(workflow: ServedWorkflow, params: dict[str, Any], size: Any) -> None:
    """`size` "WxH" to the `size` Param if the Mapping has one, else `width`/`height`."""
    if size is None or size == "auto":
        return
    if "size" in workflow.mapping.params:
        set_if_param(workflow, params, "size", size)
        return
    text = str(size).lower().replace(" ", "")
    width, _, height = text.partition("x")
    if not (width.isdigit() and height.isdigit()):
        error = ApiError(400, f'size {size!r} is not "<width>x<height>"')
        error.param = "size"
        raise error
    set_if_param(workflow, params, "width", int(width))
    set_if_param(workflow, params, "height", int(height))


def attach_images(workflow: ServedWorkflow, params: dict[str, Any], images: list[Any]) -> None:
    """Uploaded or linked images to the Workflow's image Params, in order."""
    slots = [n for n in workflow.params_of("image") if n not in params]
    if len(images) > len(slots):
        raise ApiError(
            400, f"the model {workflow.id} takes {len(slots)} input images, got {len(images)}"
        )
    for slot, image in zip(slots, images, strict=False):
        params[slot] = base64.b64encode(image).decode() if isinstance(image, bytes) else image


def image_params(
    workflow: ServedWorkflow, fields: dict[str, Any], files: dict[str, list[bytes]]
) -> dict[str, Any]:
    params = extra_params(workflow, fields, IMAGE_FIELDS)
    set_if_param(workflow, params, "prompt", fields.get("prompt"))
    apply_size(workflow, params, fields.get("size"))
    images: list[Any] = files.get("image", [])
    if not images and isinstance(fields.get("image"), str):
        images = [fields["image"]]
    attach_images(workflow, params, images)
    masks: list[Any] = files.get("mask", [])
    if not masks and isinstance(fields.get("mask"), str):
        masks = [fields["mask"]]
    if masks:
        mask_slots = workflow.params_of("mask")
        if not mask_slots:
            raise ApiError(400, f"the model {workflow.id} takes no mask")
        mask = masks[0]
        params[mask_slots[0]] = base64.b64encode(mask).decode() if isinstance(mask, bytes) else mask
    return params


def image_count(value: Any) -> int:
    """The OpenAI `n` field: how many images to make (1 when absent, at most MAX_N)."""
    if value is None:
        return 1
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"n must be an integer, got {value!r}") from None
    if not 1 <= n <= MAX_N:
        raise ApiError(400, f"n must be between 1 and {MAX_N}")
    return n


def number(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be a number, got {value!r}") from None


async def run_n(
    gateway: Gateway, workflow: ServedWorkflow, params: dict[str, Any], n: int
) -> list[Job]:
    """Run `n` results' worth of Jobs and wait for them; raises on failure or timeout.

    A `batch_size` Param gives n results from one Job; otherwise n Jobs run with
    seeds seed, seed+1, ... (the first Job's resolved seed).
    """
    jobs: list[Job] = []
    if n > 1 and "batch_size" in workflow.mapping.params and "batch_size" not in params:
        jobs.append(await submit(gateway, workflow, {**params, "batch_size": n}))
    else:
        first = await submit(gateway, workflow, params)
        jobs.append(first)
        seed_param = "seed" if "seed" in workflow.mapping.params else None
        for i in range(1, n):
            again = dict(params)
            if seed_param is not None and first.seed is not None:
                again[seed_param] = first.seed + i
            jobs.append(await submit(gateway, workflow, again))
    deadline = time.monotonic() + BLOCKING_TIMEOUT_S
    for job in jobs:
        remaining = max(0.0, deadline - time.monotonic())
        await asyncio.to_thread(gateway.jobs.wait, job, timeout=remaining)
    for job in jobs:
        if not job.done:
            for other in jobs:
                await asyncio.to_thread(gateway.jobs.cancel, other.id)
            raise ApiError(
                504,
                f"job {job.id} did not finish within {BLOCKING_TIMEOUT_S:.0f}s; cancelled",
                kind="server_error",
            )
        if job.status != "success":
            detail = job.error or f"the job ended as {job.status}"
            raise ApiError(502, f"job {job.id} failed: {detail}", kind="server_error")
    return jobs


async def submit(gateway: Gateway, workflow: ServedWorkflow, params: dict[str, Any]) -> Job:
    return await asyncio.to_thread(gateway.jobs.submit, workflow.id, params)


def images_response(
    request: Request, gateway: Gateway, jobs: list[Job], response_format: Any
) -> dict[str, Any]:
    fmt = response_format or "url"
    if fmt not in ("url", "b64_json"):
        error = ApiError(400, f"response_format must be url or b64_json, got {fmt!r}")
        error.param = "response_format"
        raise error
    data: list[dict[str, Any]] = []
    for job in jobs:
        for output in job.outputs:
            if output.type != "image":
                continue
            if fmt == "url":
                data.append({"url": file_url(request, gateway, output)})
            else:
                data.append({"b64_json": base64.b64encode(output.path.read_bytes()).decode()})
    created = int(jobs[0].submitted_at) if jobs else int(time.time())
    return {"created": created, "data": data, "seed": jobs[0].seed if jobs else None}


def file_url(request: Request, gateway: Gateway, output: JobOutput) -> str:
    """Where `/files` serves an output: its path under the Data folder's outputs."""
    relative = output.path.relative_to(gateway.config.outputs_dir).as_posix()
    return f"{str(request.base_url).rstrip('/')}/files/{relative}"


def first_output(job: Job, kind: str) -> JobOutput:
    for output in job.outputs:
        if output.type == kind:
            return output
    raise ApiError(502, f"job {job.id} produced no {kind}", kind="server_error")


def video_job(gateway: Gateway, video_id: str) -> Job:
    job = gateway.jobs.get(video_id)
    if job is None:
        raise ApiError(404, f"no video {video_id}", code="not_found")
    if not job.done:
        gateway.jobs.wait(job, timeout=0)
    return job


def video_object(job: Job, fields: dict[str, Any]) -> dict[str, Any]:
    width, height = job.params.get("width"), job.params.get("height")
    size = fields.get("size") or (f"{width}x{height}" if width and height else None)
    seconds = job.params.get("duration", fields.get("seconds"))
    error = None
    if job.status in ("error", "cancelled"):
        error = {"code": job.status, "message": job.error or f"the job ended as {job.status}"}
    return {
        "id": job.id,
        "object": "video",
        "model": job.workflow,
        "status": VIDEO_STATUS[job.status],
        "progress": 100 if job.status == "success" else int(job.progress * 100),
        "created_at": int(job.submitted_at),
        "completed_at": int(job.finished_at) if job.finished_at else None,
        "expires_at": None,
        "prompt": job.params.get("prompt"),
        "seconds": str(seconds) if seconds is not None else None,
        "size": size,
        "error": error,
        "remixed_from_video_id": None,
        "seed": job.seed,
    }


def chat_inputs(messages: Any) -> tuple[str, list[str]]:
    """The last user message's text and its images (data: or http(s) URLs)."""
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "messages must be a non-empty list")
    users = [
        cast(dict[str, Any], m)
        for m in cast(list[Any], messages)
        if isinstance(m, dict) and cast(dict[str, Any], m).get("role") == "user"
    ]
    if not users:
        raise ApiError(400, "messages need a user message")
    content = users[-1].get("content")
    if isinstance(content, str):
        return content, []
    texts: list[str] = []
    images: list[str] = []
    for part in cast(list[Any], content) if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        item = cast(dict[str, Any], part)
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            texts.append(item["text"])
        elif item.get("type") == "image_url":
            image: Any = item.get("image_url")
            url = cast(dict[str, Any], image).get("url") if isinstance(image, dict) else image
            if isinstance(url, str):
                images.append(url)
    return "\n".join(texts), images


__all__ = ["ApiError", "error_response", "router"]
