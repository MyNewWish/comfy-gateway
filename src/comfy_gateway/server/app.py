"""The ASGI app of `cg serve`: auth, `/files`, the OpenAI routes, MCP at `/mcp` and `/ui`.

Every route sits behind `BearerAuth`, the MCP server (streamable HTTP) included,
except the static test page `/ui` and its bundled Fixtures under `/ui/fixtures/`:
a browser cannot send a Bearer header when it opens a page, so the page asks for
the key and sends it on every call it makes. Without a key the server only binds
loopback, and every route (`/v1`, `/files`, `/mcp`, `/ui`) sits behind
`LoopbackOnly`, which rejects requests whose Host or Origin is not loopback (DNS
rebinding) with 421.
"""

from __future__ import annotations

import mimetypes
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from comfy_gateway import __version__
from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.jobs import BUNDLED_FIXTURES, JobError
from comfy_gateway.server.gateway import Gateway, file_path
from comfy_gateway.server.mcp_server import create_mcp
from comfy_gateway.server.openai_api import ApiError, error_response, router

UI_PATH = "/ui"
UI_PAGE = Path(__file__).resolve().parent / "ui.html"
UI_FIXTURES = ("image.png", "mask.png", "audio.wav")
"""The bundled Fixtures the test page pre-fills media Params with."""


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

    @app.get(UI_PATH, response_class=HTMLResponse)
    async def ui() -> Any:  # pyright: ignore[reportUnusedFunction]
        return HTMLResponse(UI_PAGE.read_text(encoding="utf-8"))

    @app.get(UI_PATH + "/fixtures/{name}")
    async def ui_fixture(name: str) -> Any:  # pyright: ignore[reportUnusedFunction]
        if name not in UI_FIXTURES:
            raise ApiError(404, f"no fixture {name}", code="not_found")
        media = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return FileResponse(BUNDLED_FIXTURES / name, media_type=media)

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


def is_ui_page(path: str) -> bool:
    """The static test page or one of its Fixtures: no data, so no key needed to load."""
    if path == UI_PATH:
        return True
    prefix = UI_PATH + "/fixtures/"
    return path.startswith(prefix) and path[len(prefix) :] in UI_FIXTURES


class BearerAuth:
    """Requires `Authorization: Bearer <GATEWAY_API_KEY>` on every HTTP request but `/ui`."""

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app = app
        self.key = key.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "http" and is_ui_page(scope.get("path", "")):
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
