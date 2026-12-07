"""A fake internet for tests: Hugging Face, GitHub, ComfyUI-Manager's DB and the Comfy Registry.

One aiohttp server runs in a background thread. Each service lives under its own
path prefix, and `FakeInternet.env()` gives the `.env` overrides that point
Config at them. Tests add content (`hf_file`, `github_repo`, `manager_nodes`,
`registry_node`, `pypi_package`) and read `requests` to see what the gateway sent.

Hugging Face downloads redirect to a "CDN" on a different host name
(`localhost` instead of `127.0.0.1`), so tests can check that tokens are not
forwarded across hosts: `cdn_requests` records the headers it received.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import threading
import zipfile
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web


@dataclass
class HfFile:
    repo: str
    path: str
    content: bytes
    gated: bool = False
    revision: str = "main"
    scan: str = "safe"
    """Hugging Face's pickle scan verdict: safe, suspicious or unsafe."""
    corrupt: bool = False
    """Serve different bytes than the recorded SHA-256 (a tampered file)."""
    cut_after: int | None = None
    """Drop the connection after this many bytes, once (a broken download)."""
    ranges: bool = True
    """The CDN answers Range requests with 206; False ignores them (always 200)."""
    fail_from: int | None = None
    """The CDN answers 503 to every ranged request starting at or after this byte."""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()

    @property
    def size(self) -> int:
        return len(self.content)


@dataclass
class GithubRepo:
    owner: str
    name: str
    commit: str
    files: dict[str, bytes]
    stars: int = 100
    license: str | None = "MIT"
    pushed_at: str = "2026-11-01T12:00:00Z"
    committed_at: str = "2026-10-30T08:00:00Z"


@dataclass
class ReleaseAsset:
    name: str
    content: bytes
    digest: bool = True
    """List the asset's SHA-256 as GitHub does (`digest: "sha256:..."`)."""
    corrupt: bool = False
    """Serve different bytes than the listed SHA-256 (a tampered file)."""
    cut_after: int | None = None
    """Drop the connection after this many bytes, once (a broken download)."""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass
class GithubRelease:
    owner: str
    name: str
    tag: str
    assets: dict[str, ReleaseAsset]


@dataclass
class RecordedRequest:
    method: str
    host: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]


@dataclass
class FakeInternet:
    url: str = ""
    hf_token: str = "hf_fake_token"
    hf_files: dict[tuple[str, str], HfFile] = field(default_factory=dict)
    github: dict[tuple[str, str], GithubRepo] = field(default_factory=dict)
    releases: dict[tuple[str, str], GithubRelease] = field(default_factory=dict)
    manager_node_map: dict[str, Any] = field(default_factory=dict)
    manager_node_list: dict[str, Any] = field(default_factory=lambda: {"custom_nodes": []})
    registry: dict[str, dict[str, Any]] = field(default_factory=dict)
    pypi: set[str] = field(default_factory=set)
    civitai_token: str = "civitai_fake_token"
    civitai_models: dict[str, bytes] = field(default_factory=dict)
    requests: list[RecordedRequest] = field(default_factory=list)

    def civitai_model(self, version_id: str, content: bytes) -> str:
        """A Civitai model version that downloads only with CIVITAI_TOKEN; returns its URL."""
        self.civitai_models[version_id] = content
        return f"{self.url}/civitai/api/download/models/{version_id}"

    def env(self) -> dict[str, str]:
        return {
            "HF_ENDPOINT": f"{self.url}/hf",
            "CG_GITHUB_URL": f"{self.url}/github",
            "CG_GITHUB_API_URL": f"{self.url}/github-api",
            "CG_MANAGER_DB_URL": f"{self.url}/manager",
            "CG_REGISTRY_URL": f"{self.url}/registry",
            "CG_PYPI_URL": f"{self.url}/pypi-site",
            "CG_CIVITAI_URL": f"{self.url}/civitai",
        }

    def hf_file(self, repo: str, path: str, content: bytes, **options: Any) -> HfFile:
        file = HfFile(repo, path, content, **options)
        self.hf_files[(repo, path)] = file
        return file

    def hf_url(self, file: HfFile) -> str:
        return f"{self.url}/hf/{file.repo}/resolve/{file.revision}/{file.path}"

    def github_repo(
        self, owner: str, name: str, commit: str, files: dict[str, bytes | str], **options: Any
    ) -> GithubRepo:
        encoded = {p: c.encode() if isinstance(c, str) else c for p, c in files.items()}
        repo = GithubRepo(owner, name, commit, encoded, **options)
        self.github[(owner, name)] = repo
        return repo

    def github_release(
        self, owner: str, name: str, tag: str, assets: dict[str, bytes], **options: Any
    ) -> GithubRelease:
        """Publish the latest release; `options` apply to every asset (corrupt, cut_after, ...)."""
        release = GithubRelease(
            owner, name, tag, {n: ReleaseAsset(n, c, **options) for n, c in assets.items()}
        )
        self.releases[(owner, name)] = release
        return release

    def release_asset_url(self, release: GithubRelease, asset: str) -> str:
        return (
            f"{self.url}/github/{release.owner}/{release.name}/releases/download/"
            f"{release.tag}/{asset}"
        )

    def manager_nodes(self, repo_url: str, classes: list[str], *, title: str = "") -> None:
        """List a Node pack in ComfyUI-Manager's DB as providing `classes`."""
        self.manager_node_map[repo_url] = [classes, {"title_aux": title or repo_url}]
        self.manager_node_list["custom_nodes"].append(
            {
                "author": repo_url.rstrip("/").split("/")[-2],
                "title": title or repo_url,
                "reference": repo_url,
                "files": [repo_url],
                "install_type": "git-clone",
                "description": "",
            }
        )

    def registry_node(self, node_id: str, **info: Any) -> None:
        self.registry[node_id] = {"id": node_id, **info}

    def pypi_package(self, *names: str) -> None:
        """Publish packages on the fake PyPI (any other name is unknown there)."""
        self.pypi.update(n.lower() for n in names)

    def requests_to(self, prefix: str) -> list[RecordedRequest]:
        return [r for r in self.requests if r.path.startswith(prefix)]

    @property
    def cdn_requests(self) -> list[RecordedRequest]:
        return self.requests_to("/cdn/")


def build_app(net: FakeInternet) -> web.Application:
    routes = web.RouteTableDef()

    @web.middleware
    async def record(request: web.Request, handler: Any) -> web.StreamResponse:
        net.requests.append(
            RecordedRequest(
                request.method,
                request.host.split(":")[0],
                request.path,
                dict(request.query),
                dict(request.headers),
            )
        )
        return await handler(request)

    def authorized(request: web.Request) -> bool:
        return request.headers.get("Authorization") == f"Bearer {net.hf_token}"

    def repo_files(repo: str) -> list[HfFile]:
        return [f for (r, _), f in net.hf_files.items() if r == repo]

    # Hugging Face

    @routes.get("/hf/api/models")
    async def hf_search(request: web.Request) -> web.Response:
        search = request.query.get("search", "").lower()
        author = request.query.get("author")
        repos = sorted({f.repo for f in net.hf_files.values()})
        hits = [
            {"id": repo, "modelId": repo}
            for repo in repos
            if (author is None or repo.split("/")[0] == author)
            and (search in repo.lower() or any(search in f.path.lower() for f in repo_files(repo)))
        ]
        return web.json_response(hits)

    @routes.get("/hf/api/models/{org}/{name}")
    async def hf_model(request: web.Request) -> web.Response:
        repo = f"{request.match_info['org']}/{request.match_info['name']}"
        files = repo_files(repo)
        if not files:
            raise web.HTTPNotFound()
        info: dict[str, Any] = {
            "id": repo,
            "sha": hashlib.sha1(repo.encode()).hexdigest(),
            "gated": "auto" if any(f.gated for f in files) else False,
            "siblings": [{"rfilename": f.path} for f in files],
        }
        if request.query.get("securityStatus"):
            info["securityRepoStatus"] = {
                "scansDone": True,
                "filesWithIssues": [
                    {"path": f.path, "level": f.scan} for f in files if f.scan != "safe"
                ],
            }
        return web.json_response(info)

    @routes.get("/hf/api/models/{org}/{name}/tree/{revision}")
    async def hf_tree(request: web.Request) -> web.Response:
        repo = f"{request.match_info['org']}/{request.match_info['name']}"
        return web.json_response(
            [
                {
                    "type": "file",
                    "path": f.path,
                    "size": f.size,
                    "oid": hashlib.sha1(f.content).hexdigest(),
                    "lfs": {"oid": f.sha256, "size": f.size, "pointerSize": 134},
                }
                for f in repo_files(repo)
            ]
        )

    async def hf_resolve(request: web.Request) -> web.StreamResponse:
        repo = f"{request.match_info['org']}/{request.match_info['name']}"
        file = net.hf_files.get((repo, request.match_info["path"]))
        if file is None:
            return web.Response(status=404, headers={"X-Error-Code": "EntryNotFound"})
        if file.gated and not authorized(request):
            return web.Response(
                status=401,
                headers={"X-Error-Code": "GatedRepo"},
                text=f"Access to model {repo} is restricted. You must have access to it.",
            )
        headers = {
            "X-Linked-Size": str(file.size),
            "X-Linked-Etag": f'"{file.sha256}"',
            "ETag": f'"{file.sha256}"',
            "X-Repo-Commit": hashlib.sha1(repo.encode()).hexdigest(),
            "Location": f"{cdn_base(request)}/cdn/{repo}/{file.path}",
        }
        return web.Response(status=302, headers=headers)

    def cdn_base(request: web.Request) -> str:
        port = request.url.port
        return f"http://localhost:{port}"

    routes.get("/hf/{org}/{name}/resolve/{revision}/{path:.+}")(hf_resolve)

    async def cdn(request: web.Request) -> web.StreamResponse:
        repo = f"{request.match_info['org']}/{request.match_info['name']}"
        file = net.hf_files.get((repo, request.match_info["path"]))
        if file is None:
            raise web.HTTPNotFound()
        content = file.content
        if file.corrupt:
            content = bytes(b ^ 0xFF for b in content)
        start, end = 0, len(content) - 1
        status = 200
        range_header = request.headers.get("Range") if file.ranges else None
        if range_header and range_header.startswith("bytes="):
            first, _, last = range_header[6:].partition("-")
            start = int(first or 0)
            end = min(int(last), end) if last else end
            if file.fail_from is not None and start >= file.fail_from:
                return web.Response(status=503)
            if start >= len(content):
                return web.Response(
                    status=416, headers={"Content-Range": f"bytes */{len(content)}"}
                )
            status = 206
        body = content[start : end + 1]
        headers = {
            "Content-Length": str(len(body)),
            "Accept-Ranges": "bytes",
            "ETag": f'"{file.sha256}"',
        }
        if status == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{len(content)}"
        response = web.StreamResponse(status=status, headers=headers)
        await response.prepare(request)
        if request.method == "HEAD":
            return response
        if file.cut_after is not None and start < file.cut_after < start + len(body):
            await response.write(body[: file.cut_after - start])
            file.cut_after = None
            assert request.transport is not None
            request.transport.close()
            return response
        await response.write(body)
        await response.write_eof()
        return response

    routes.get("/cdn/{org}/{name}/{path:.+}")(cdn)

    # GitHub

    def github_repo(request: web.Request) -> GithubRepo:
        repo = net.github.get((request.match_info["owner"], request.match_info["repo"]))
        if repo is None:
            raise web.HTTPNotFound()
        return repo

    @routes.get("/github/{owner}/{repo}/archive/{ref}.zip")
    async def github_zip(request: web.Request) -> web.Response:
        repo = github_repo(request)
        if request.match_info["ref"] != repo.commit:
            raise web.HTTPNotFound()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path, content in repo.files.items():
                archive.writestr(f"{repo.name}-{repo.commit}/{path}", content)
        return web.Response(body=buffer.getvalue(), content_type="application/zip")

    @routes.get("/github/{owner}/{repo}/raw/{ref}/{path:.+}")
    async def github_raw(request: web.Request) -> web.Response:
        repo = github_repo(request)
        content = repo.files.get(request.match_info["path"])
        if request.match_info["ref"] not in (repo.commit, "main") or content is None:
            raise web.HTTPNotFound()
        return web.Response(body=content)

    @routes.get("/github-api/repos/{owner}/{repo}")
    async def github_info(request: web.Request) -> web.Response:
        repo = github_repo(request)
        return web.json_response(
            {
                "full_name": f"{repo.owner}/{repo.name}",
                "html_url": f"https://github.com/{repo.owner}/{repo.name}",
                "owner": {"login": repo.owner},
                "stargazers_count": repo.stars,
                "pushed_at": repo.pushed_at,
                "default_branch": "main",
                "license": {"spdx_id": repo.license} if repo.license else None,
            }
        )

    @routes.get("/github-api/repos/{owner}/{repo}/commits/{ref}")
    async def github_commit(request: web.Request) -> web.Response:
        repo = github_repo(request)
        if request.match_info["ref"] not in (repo.commit, "main", "HEAD"):
            raise web.HTTPNotFound()
        date = repo.committed_at
        return web.json_response(
            {
                "sha": repo.commit,
                "html_url": f"https://github.com/{repo.owner}/{repo.name}/commit/{repo.commit}",
                "commit": {"committer": {"date": date}, "author": {"date": date}},
            }
        )

    def github_release(request: web.Request) -> GithubRelease:
        release = net.releases.get((request.match_info["owner"], request.match_info["repo"]))
        if release is None:
            raise web.HTTPNotFound()
        return release

    @routes.get("/github-api/repos/{owner}/{repo}/releases/latest")
    async def latest_release(request: web.Request) -> web.Response:
        release = github_release(request)
        return web.json_response(
            {
                "tag_name": release.tag,
                "html_url": f"https://github.com/{release.owner}/{release.name}/releases/tag/"
                f"{release.tag}",
                "assets": [
                    {
                        "name": asset.name,
                        "size": len(asset.content),
                        "digest": f"sha256:{asset.sha256}" if asset.digest else None,
                        "browser_download_url": net.release_asset_url(release, asset.name),
                    }
                    for asset in release.assets.values()
                ],
            }
        )

    @routes.get("/github/{owner}/{repo}/releases/download/{tag}/{asset}")
    async def release_download(request: web.Request) -> web.StreamResponse:
        release = github_release(request)
        asset = release.assets.get(request.match_info["asset"])
        if asset is None or request.match_info["tag"] != release.tag:
            raise web.HTTPNotFound()
        content = bytes(b ^ 0xFF for b in asset.content) if asset.corrupt else asset.content
        response, body = await ranged(request, content)
        if asset.cut_after is not None and 0 < asset.cut_after - response_start(response) < len(
            body
        ):
            await response.write(body[: asset.cut_after - response_start(response)])
            asset.cut_after = None
            assert request.transport is not None
            request.transport.close()
            return response
        await response.write(body)
        await response.write_eof()
        return response

    def response_start(response: web.StreamResponse) -> int:
        content_range = response.headers.get("Content-Range", "bytes 0-")
        return int(content_range.removeprefix("bytes ").split("-")[0])

    async def ranged(request: web.Request, content: bytes) -> tuple[web.StreamResponse, bytes]:
        """Start a 200 or 206 reply for the requested byte range of `content`."""
        start, end, status = 0, len(content) - 1, 200
        range_header = request.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            first, _, last = range_header[6:].partition("-")
            start, status = int(first or 0), 206
            end = int(last) if last else end
        body = content[start : end + 1]
        headers = {"Content-Length": str(len(body)), "Accept-Ranges": "bytes"}
        if status == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{len(content)}"
        response = web.StreamResponse(status=status, headers=headers)
        await response.prepare(request)
        return response, body

    # ComfyUI-Manager DB

    @routes.get("/manager/extension-node-map.json")
    async def node_map(_: web.Request) -> web.Response:
        return web.json_response(net.manager_node_map)

    @routes.get("/manager/custom-node-list.json")
    async def node_list(_: web.Request) -> web.Response:
        return web.json_response(net.manager_node_list)

    # Comfy Registry

    @routes.get("/registry/nodes/{node_id}")
    async def registry_node(request: web.Request) -> web.Response:
        node = net.registry.get(request.match_info["node_id"])
        if node is None:
            raise web.HTTPNotFound()
        return web.json_response(node)

    @routes.get("/registry/nodes/{node_id}/versions")
    async def registry_versions(request: web.Request) -> web.Response:
        node = net.registry.get(request.match_info["node_id"])
        if node is None:
            raise web.HTTPNotFound()
        return web.json_response(node.get("versions", []))

    # PyPI

    @routes.get("/pypi-site/pypi/{name}/json")
    async def pypi_project(request: web.Request) -> web.Response:
        name = request.match_info["name"].lower()
        if name not in net.pypi:
            raise web.HTTPNotFound()
        return web.json_response({"info": {"name": name}, "releases": {"1.0": []}})

    # Civitai

    @routes.get("/civitai/api/download/models/{version}")
    async def civitai_download(request: web.Request) -> web.Response:
        content = net.civitai_models.get(request.match_info["version"])
        if content is None:
            raise web.HTTPNotFound()
        if request.headers.get("Authorization") != f"Bearer {net.civitai_token}":
            raise web.HTTPUnauthorized()
        return web.Response(body=content, content_type="application/octet-stream")

    app = web.Application(middlewares=[record])
    app.add_routes(routes)
    return app


@dataclass
class _Server:
    loop: asyncio.AbstractEventLoop
    runner: web.AppRunner
    thread: threading.Thread


def _start(app: web.Application) -> tuple[_Server, int]:
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    runner = web.AppRunner(app, access_log=None)
    port_box: list[int] = []

    def run() -> None:
        asyncio.set_event_loop(loop)

        async def setup() -> None:
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            server = site._server  # pyright: ignore[reportPrivateUsage]
            assert server is not None
            port_box.append(server.sockets[0].getsockname()[1])  # pyright: ignore[reportAttributeAccessIssue]

        loop.run_until_complete(setup())
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=run, daemon=True, name="fake-internet")
    thread.start()
    if not ready.wait(10):
        raise RuntimeError("fake internet did not start")
    return _Server(loop, runner, thread), port_box[0]


def _stop(server: _Server) -> None:
    asyncio.run_coroutine_threadsafe(server.runner.cleanup(), server.loop).result(10)
    server.loop.call_soon_threadsafe(server.loop.stop)
    server.thread.join(10)
    server.loop.close()


def serve() -> Generator[FakeInternet, None, None]:
    """Run a FakeInternet for the duration of the generator (used by the pytest fixture)."""
    net = FakeInternet()
    server, port = _start(build_app(net))
    net.url = f"http://127.0.0.1:{port}"
    try:
        yield net
    finally:
        _stop(server)
