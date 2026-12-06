"""The MCP server: the served Workflows as MCP tools and prompts.

Generic tools by default (ADR 0003): `list_workflows`, `describe_workflow`,
`run_workflow`, `get_job`, `cancel_job`. With `MCP_TOOLS=per_workflow` each
Workflow is its own tool, typed from its Mapping, next to `get_job` and
`cancel_job`. Each Workflow's `prompt_guide` is an MCP prompt named after it.

Running waits up to `wait_s` (default 60) with progress notifications; a Job
still running then is returned as `{job_id, status, progress}` for `get_job`.
Outputs are returned as a local path and a `/files` URL; images are inlined
only with `return_image: true`.

`create_mcp(gateway)` is protocol-independent: `create_app` mounts it over
streamable HTTP at `/mcp`, and `cg mcp --stdio` runs it on stdin/stdout.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import queue
import time
from typing import Any, cast

import anyio
import anyio.to_thread
import mcp_types as types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from starlette.requests import Request

from comfy_gateway import __version__
from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.jobs import Job, JobError, Progress
from comfy_gateway.mapping import Param
from comfy_gateway.server.gateway import Gateway, ServedWorkflow

log = logging.getLogger("comfy_gateway.server.mcp")

GENERIC = "generic"
PER_WORKFLOW = "per_workflow"
DEFAULT_WAIT_S = 60.0
MAX_WAIT_S = 600.0
READY_WAIT_S = 15.0
"""How long a call waits for a starting Gateway before answering that ComfyUI is down."""
POLL_S = 0.25

INSTRUCTIONS = (
    "Runs local ComfyUI Workflows. Call list_workflows, then describe_workflow for the "
    "Params and prompt_guide, then run_workflow. A Job still running after wait_s comes "
    "back as a job_id: poll it with get_job. Results are local paths and URLs; pass "
    "return_image: true to get images inline."
)
MEDIA_HINT = "a local path (under the allowed input folders), an http(s) URL, a data: URL or base64"
JSON_TYPES = {"string": "string", "int": "integer", "number": "number", "bool": "boolean"}


class ToolFailure(Exception):
    """A tool call that answers with `isError` and this message."""


def create_mcp(gateway: Gateway) -> Server[Any]:
    """The MCP server for `gateway`, for any transport."""
    tools = _Tools(gateway)
    return Server(
        "comfy-gateway",
        version=__version__,
        instructions=INSTRUCTIONS,
        on_list_tools=tools.list_tools,
        on_call_tool=tools.call_tool,
        on_list_prompts=tools.list_prompts,
        on_get_prompt=tools.get_prompt,
    )


class _Tools:
    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway
        self.per_workflow = gateway.config.mcp_tools == PER_WORKFLOW

    # -- tools/list and tools/call -------------------------------------------------

    async def list_tools(
        self, _ctx: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        if not self.per_workflow:
            return types.ListToolsResult(tools=GENERIC_TOOLS + JOB_TOOLS)
        await self._ready()
        typed = [_workflow_tool(w) for w in self.gateway.workflows.values()]
        return types.ListToolsResult(tools=typed + JOB_TOOLS)

    async def call_tool(
        self, ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        args = dict(params.arguments or {})
        try:
            await self._ready()
            if params.name == "get_job":
                return self._job_result(ctx, await self._refresh(self._job(args)), args)
            if params.name == "cancel_job":
                return await self._cancel(args)
            if not self.per_workflow:
                if params.name == "list_workflows":
                    return _result(self._list_workflows())
                if params.name == "describe_workflow":
                    return _result(_describe(self._workflow(_text(args, "workflow"))))
                if params.name == "run_workflow":
                    workflow = self._workflow(_text(args, "workflow"))
                    given: Any = args.get("params") or {}
                    if not isinstance(given, dict):
                        raise ToolFailure("params must be an object of Param values")
                    return await self._run(ctx, workflow, cast(dict[str, Any], given), args)
            elif params.name in self.gateway.workflows:
                workflow = self.gateway.workflows[params.name]
                request = {k: v for k, v in args.items() if k not in RUN_OPTIONS}
                return await self._run(ctx, workflow, request, args)
            raise ToolFailure(f"unknown tool {params.name}")
        except ToolFailure as error:
            return _failure(str(error))
        except JobError as error:
            return _failure(f"invalid request: {error}")
        except ComfyRejected as error:
            return _failure(f"ComfyUI refused the job: {error}")
        except ComfyUnavailable as error:
            return _failure(f"ComfyUI is not reachable: {error}")

    async def _ready(self) -> None:
        if not await anyio.to_thread.run_sync(self.gateway.wait_ready, READY_WAIT_S):
            raise ComfyUnavailable("ComfyUI is starting or down")

    def _list_workflows(self) -> dict[str, Any]:
        workflows = [
            {
                "id": w.id,
                "kind": w.mapping.kind,
                "untested": w.untested,
                "params": list(w.mapping.params),
            }
            for w in self.gateway.workflows.values()
        ]
        return {"workflows": workflows}

    def _workflow(self, workflow_id: str) -> ServedWorkflow:
        workflow = self.gateway.workflow(workflow_id)
        if workflow is None:
            known = ", ".join(self.gateway.workflows) or "none"
            raise ToolFailure(f"no Workflow {workflow_id} (served: {known})")
        return workflow

    def _job(self, args: dict[str, Any]) -> Job:
        job_id = _text(args, "job_id")
        job = self.gateway.jobs.get(job_id)
        if job is None:
            raise ToolFailure(f"no Job {job_id} in this server (Jobs are kept in memory)")
        return job

    async def _refresh(self, job: Job) -> Job:
        """Look at ComfyUI's history once: finished Jobs are only collected by a wait."""
        if job.done:
            return job
        jobs = self.gateway.jobs
        return await anyio.to_thread.run_sync(lambda: jobs.wait(job, timeout=0))

    async def _run(
        self,
        ctx: ServerRequestContext[Any],
        workflow: ServedWorkflow,
        request: dict[str, Any],
        args: dict[str, Any],
    ) -> types.CallToolResult:
        wait_s = _number(args, "wait_s", DEFAULT_WAIT_S)
        updates: queue.SimpleQueue[Progress] = queue.SimpleQueue()
        jobs = self.gateway.jobs
        job = await anyio.to_thread.run_sync(
            lambda: jobs.submit(workflow.id, request, on_progress=updates.put)
        )
        sent = 0
        deadline = time.monotonic() + max(0.0, min(wait_s, MAX_WAIT_S))
        while True:
            remaining = deadline - time.monotonic()
            step = max(0.0, min(POLL_S, remaining))
            await anyio.to_thread.run_sync(lambda step=step: jobs.wait(job, timeout=step))
            while not updates.empty():
                update = updates.get()
                sent += 1
                node = f" node {update.node}" if update.node else ""
                await ctx.session.report_progress(
                    sent, None, f"{job.id} {update.value}/{update.max}{node}"
                )
            if job.done or remaining <= 0:
                break
        return self._job_result(ctx, job, args)

    async def _cancel(self, args: dict[str, Any]) -> types.CallToolResult:
        job = self._job(args)
        cancelled = await anyio.to_thread.run_sync(self.gateway.jobs.cancel, job.id)
        return _result({"job_id": job.id, "cancelled": cancelled, "status": job.status})

    def _job_result(
        self, ctx: ServerRequestContext[Any], job: Job, args: dict[str, Any]
    ) -> types.CallToolResult:
        body: dict[str, Any] = {
            "job_id": job.id,
            "workflow": job.workflow,
            "status": job.status,
            "progress": round(job.progress if not job.done else 1.0, 3),
        }
        if not job.done:
            body["next"] = "call get_job with this job_id"
            return _result(body)
        body["seed"] = job.seed
        if job.error:
            body["error"] = job.error
        base = self._base_url(ctx)
        body["outputs"] = [
            {
                "name": o.name,
                "type": o.type,
                "path": str(o.path),
                "url": f"{base}/files/"
                + o.path.relative_to(self.gateway.config.outputs_dir).as_posix(),
            }
            for o in job.outputs
        ]
        content: list[types.ContentBlock] = [types.TextContent(text=json.dumps(body))]
        if args.get("return_image") is True:
            for output in job.outputs:
                if output.type == "image":
                    mime = mimetypes.guess_type(output.path.name)[0] or "image/png"
                    data = base64.b64encode(output.path.read_bytes()).decode()
                    content.append(types.ImageContent(data=data, mime_type=mime))
        return types.CallToolResult(
            content=content, structured_content=body, is_error=job.status == "error"
        )

    def _base_url(self, ctx: ServerRequestContext[Any]) -> str:
        request: object = ctx.request
        if isinstance(request, Request):
            return str(request.base_url).rstrip("/")
        config = self.gateway.config
        host = f"[{config.serve_host}]" if ":" in config.serve_host else config.serve_host
        return f"http://{host}:{config.serve_port}"

    # -- prompts --------------------------------------------------------------------

    async def list_prompts(
        self, _ctx: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        await self._ready()
        prompts = [
            types.Prompt(
                name=w.id,
                description=f"How to write prompts for the {w.id} Workflow ({w.mapping.kind})",
                arguments=[
                    types.PromptArgument(
                        name="request", description="what you want the Workflow to make"
                    )
                ],
            )
            for w in self.gateway.workflows.values()
            if w.mapping.prompt_guide
        ]
        return types.ListPromptsResult(prompts=prompts)

    async def get_prompt(
        self, _ctx: ServerRequestContext[Any], params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        await self._ready()
        workflow = self.gateway.workflow(params.name)
        if workflow is None or not workflow.mapping.prompt_guide:
            raise ValueError(f"no prompt {params.name}")
        guide = workflow.mapping.prompt_guide
        text = f"Prompt guide for the {workflow.id} Workflow:\n{guide}"
        wanted = (params.arguments or {}).get("request")
        if wanted:
            text += f"\n\nWrite the prompt Param for this request: {wanted}"
        return types.GetPromptResult(
            description=f"prompt_guide of {workflow.id}",
            messages=[types.PromptMessage(role="user", content=types.TextContent(text=text))],
        )


# -- tool definitions ---------------------------------------------------------------

RUN_OPTIONS: dict[str, dict[str, Any]] = {
    "wait_s": {
        "type": "number",
        "minimum": 0,
        "maximum": MAX_WAIT_S,
        "default": DEFAULT_WAIT_S,
        "description": "seconds to wait for the result (progress is notified meanwhile); "
        "a Job still running then is returned as a job_id for get_job",
    },
    "return_image": {
        "type": "boolean",
        "default": False,
        "description": "also return image outputs inline (costs tokens); "
        "by default only their path and URL",
    },
}
JOB_ID = {"type": "string", "description": "the job_id from run_workflow"}

GENERIC_TOOLS = [
    types.Tool(
        name="list_workflows",
        description="List the Workflows this gateway serves: id, kind and Param names.",
        input_schema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="describe_workflow",
        description="A Workflow's Params (JSON Schema), outputs and prompt_guide. "
        "Read before the first run_workflow of a Workflow.",
        input_schema={
            "type": "object",
            "properties": {"workflow": {"type": "string", "description": "a Workflow id"}},
            "required": ["workflow"],
        },
    ),
    types.Tool(
        name="run_workflow",
        description="Run a Workflow. Waits up to wait_s, then returns the outputs (path and "
        "URL) or, if still running, {job_id, status, progress} for get_job.",
        input_schema={
            "type": "object",
            "properties": {
                "workflow": {"type": "string", "description": "a Workflow id"},
                "params": {
                    "type": "object",
                    "description": "Param values as described by describe_workflow",
                },
                **RUN_OPTIONS,
            },
            "required": ["workflow"],
        },
    ),
]
JOB_TOOLS = [
    types.Tool(
        name="get_job",
        description="A Job's status and progress; its outputs (path and URL) once finished.",
        input_schema={
            "type": "object",
            "properties": {"job_id": JOB_ID, "return_image": RUN_OPTIONS["return_image"]},
            "required": ["job_id"],
        },
    ),
    types.Tool(
        name="cancel_job",
        description="Cancel a queued or running Job this gateway started.",
        input_schema={
            "type": "object",
            "properties": {"job_id": JOB_ID},
            "required": ["job_id"],
        },
    ),
]


def _workflow_tool(workflow: ServedWorkflow) -> types.Tool:
    schema = _params_schema(workflow)
    schema["properties"].update(RUN_OPTIONS)
    guide = workflow.mapping.prompt_guide
    description = f"Run the {workflow.id} Workflow ({workflow.mapping.kind})."
    if workflow.untested:
        description += " This Workflow is untested: no Test run has passed yet."
    if guide:
        description += f" Prompt guide: {guide}"
    return types.Tool(name=workflow.id, description=description, input_schema=schema)


def _describe(workflow: ServedWorkflow) -> dict[str, Any]:
    return {
        "id": workflow.id,
        "kind": workflow.mapping.kind,
        "untested": workflow.untested,
        "params": _params_schema(workflow),
        "outputs": [{"name": o.name, "type": o.type} for o in workflow.mapping.outputs],
        "prompt_guide": workflow.mapping.prompt_guide,
    }


def _params_schema(workflow: ServedWorkflow) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in workflow.mapping.params.items():
        properties[name] = _param_schema(param)
        if param.required and param.default is None and param.from_ is None:
            required.append(name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _param_schema(param: Param) -> dict[str, Any]:
    out: dict[str, Any] = {"type": JSON_TYPES.get(param.type, "string")}
    notes: list[str] = []
    if param.description:
        notes.append(param.description)
    if param.type not in JSON_TYPES:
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


# -- helpers --------------------------------------------------------------------------


def _result(body: dict[str, Any]) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(text=json.dumps(body))], structured_content=body
    )


def _failure(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=message)], is_error=True)


def _text(args: dict[str, Any], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value:
        raise ToolFailure(f"{name} is required")
    return value


def _number(args: dict[str, Any], name: str, default: float) -> float:
    value = args.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolFailure(f"{name} must be a number of seconds")
    return float(value)
