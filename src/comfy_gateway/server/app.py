"""The ASGI app of `cg serve`: auth, `/files`, the OpenAI routes and MCP at `/mcp`.

Every route sits behind `BearerAuth`, the MCP server (streamable HTTP) included.
Without a key the server only binds loopback, and every route (`/v1`, `/files`,
`/mcp`) sits behind `LoopbackOnly`, which rejects requests whose Host or Origin
is not loopback (DNS rebinding) with 421.
"""

from __future__ import annotations

import mimetypes
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from comfy_gateway import __version__
from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.jobs import JobError
from comfy_gateway.server.gateway import Gateway, file_path
from comfy_gateway.server.mcp_server import create_mcp
from comfy_gateway.server.openai_api import ApiError, error_response, router


def create_app(gateway: Gateway) -> FastAPI:
    """The app serving `gateway`; the caller starts and closes the Gateway."""
    key = gateway.config.secret("GATEWAY_API_KEY")
    # DNS rebinding protection for /mcp too comes from LoopbackOnly below.
    sessions = StreamableHTTPSessionManager(app=create_mcp(gateway))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        async with sessions.run():
            yield

    app = FastAPI(
        title="comfy-gateway",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.gateway = gateway

    async def on_error(_: Request, error: Exception) -> JSONResponse:
        return error_response(error)

    for kind in (ApiError, JobError, ComfyUnavailable, ComfyRejected):
        app.add_exception_handler(kind, on_error)

    @app.get("/files/{relative:path}")
    async def files(relative: str) -> Any:  # pyright: ignore[reportUnusedFunction]
        path = file_path(gateway.config, relative)
        if path is None:
            raise ApiError(404, f"no file {relative}", code="not_found")
        media = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media)

    app.include_router(router(gateway))
    app.router.routes.append(Route("/mcp", endpoint=StreamableHTTPASGIApp(sessions)))
    if key:
        app.add_middleware(BearerAuth, key=key)
    else:
        app.add_middleware(LoopbackOnly)
    return app


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})


def is_loopback_host(value: str) -> bool:
    """`host[:port]` names this machine's loopback interface."""
    host = value.strip().lower()
    name = host[: host.find("]") + 1] if host.startswith("[") else host.partition(":")[0]
    return name in LOOPBACK_HOSTS


class LoopbackOnly:
    """Keyless mode: only requests addressed to loopback, from a loopback page (or none).

    A web page on another site that rebinds its name to 127.0.0.1 still sends its
    own name as Host and Origin; both are refused with 421.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        host = headers.get(b"host", b"").decode("latin-1")
        origin = headers.get(b"origin", b"").decode("latin-1")
        origin_ok = not origin or (
            origin.startswith(("http://", "https://"))
            and is_loopback_host(origin.split("://", 1)[1].split("/", 1)[0])
        )
        if is_loopback_host(host) and origin_ok:
            await self.app(scope, receive, send)
            return
        error = ApiError(421, "only loopback Host and Origin are served without GATEWAY_API_KEY")
        error.code = "misdirected_request"
        await error.response()(scope, receive, send)


class BearerAuth:
    """Requires `Authorization: Bearer <GATEWAY_API_KEY>` on every HTTP request."""

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app = app
        self.key = key.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        scheme, _, given = headers.get(b"authorization", b"").partition(b" ")
        if scheme.lower() == b"bearer" and secrets.compare_digest(given.strip(), self.key):
            await self.app(scope, receive, send)
            return
        error = ApiError(401, "missing or wrong API key (Authorization: Bearer <key>)")
        error.code = "invalid_api_key"
        response = error.response()
        response.headers["WWW-Authenticate"] = "Bearer"
        await response(scope, receive, send)
