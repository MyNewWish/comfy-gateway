"""The ASGI app of `cg serve`: auth, `/files`, the OpenAI routes (and later MCP).

Every route sits behind `BearerAuth`, so anything mounted on the app later
(the MCP server at `/mcp`) is protected the same way.
"""

from __future__ import annotations

import mimetypes
import secrets
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from comfy_gateway import __version__
from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.jobs import JobError
from comfy_gateway.server.gateway import Gateway, file_path
from comfy_gateway.server.openai_api import ApiError, error_response, router


def create_app(gateway: Gateway) -> FastAPI:
    """The app serving `gateway`; the caller starts and closes the Gateway."""
    app = FastAPI(title="comfy-gateway", version=__version__, docs_url=None, redoc_url=None)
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
    key = gateway.config.secret("GATEWAY_API_KEY")
    if key:
        app.add_middleware(BearerAuth, key=key)
    return app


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
