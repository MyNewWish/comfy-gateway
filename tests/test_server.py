"""The OpenAI-compatible API, through the OpenAI Python SDK against the fake ComfyUI.

The server's HTTP surface is reached in-process through an ASGI transport; the
Gateway behind it is started the way `cg serve` starts it.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx2 as httpx
import openai
import pytest
from openai import AsyncOpenAI

from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.jobs import probe
from comfy_gateway.output import ExitCode
from comfy_gateway.server import Gateway, create_app
from fakes.plugin import FakeComfy
from test_validate_cli import add_workflow, read_mapping, write_mapping

PNG = (
    Path(__file__).parent.parent / "src" / "comfy_gateway" / "fixtures" / "image.png"
).read_bytes()
BASE = "http://127.0.0.1:8100"


def add_video_workflow(project: Path) -> Path:
    """A video Workflow whose frame count follows `duration` (8 fps)."""
    folder = add_workflow(project, "clip", "video")
    data = read_mapping(folder)
    data["params"]["duration"] = {"type": "number", "default": 1, "min": 0.5, "binds": []}
    data["params"]["batch_size"].update(
        {"from": "duration", "transform": [{"mul": 8}, {"round_to": 1}]}
    )
    data["params"]["batch_size"].pop("default", None)
    write_mapping(folder, data)
    return folder


def add_caption_workflow(project: Path) -> Path:
    folder = add_workflow(project, "caption", "caption")
    data = read_mapping(folder)
    data["params"]["prompt"] = {"type": "string", "default": "", "binds": [{"to": "2.value"}]}
    write_mapping(folder, data)
    return folder


def append_env(project: Path, **settings: str) -> None:
    with (project / ".env").open("a") as env:
        env.writelines(f"{key}={value}\n" for key, value in settings.items())


@pytest.fixture
def project(project_dir: Path, fake_comfy_launcher: FakeComfy) -> Path:
    """Workflows of every kind; ComfyUI not started (autostart is on by default)."""
    add_workflow(project_dir, "txt2img")
    add_workflow(project_dir, "edit", "edit_two_refs")
    add_workflow(project_dir, "music", "music")
    add_video_workflow(project_dir)
    add_caption_workflow(project_dir)
    return project_dir


@pytest.fixture
def gateway(project: Path, fake_comfy: FakeComfy) -> Iterator[Gateway]:
    gateway = Gateway(Config.load(project))
    gateway.start()
    assert gateway.wait_ready(30)
    try:
        yield gateway
    finally:
        gateway.close()


def sdk(gateway: Gateway, api_key: str = "unused") -> AsyncOpenAI:
    transport = httpx.ASGITransport(app=create_app(gateway))
    return AsyncOpenAI(
        api_key=api_key,
        base_url=f"{BASE}/v1",
        http_client=httpx.AsyncClient(transport=transport, base_url=BASE, timeout=60),
        max_retries=0,
    )


@pytest.fixture
async def client(gateway: Gateway) -> AsyncIterator[AsyncOpenAI]:
    async with sdk(gateway) as client:
        yield client


async def fetch(client: AsyncOpenAI, url: str) -> httpx.Response:
    http: httpx.AsyncClient = client._client  # pyright: ignore[reportPrivateUsage]
    return await http.get(url, headers={"Authorization": f"Bearer {client.api_key}"})


async def test_models_lists_one_model_per_workflow(client: AsyncOpenAI) -> None:
    models = [m.id async for m in client.models.list()]

    assert sorted(models) == ["caption", "clip", "edit", "music", "txt2img"]


async def test_models_mark_untested_workflows_and_still_serve_them(
    project: Path,
    client: AsyncOpenAI,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project))
    assert main(["test", "txt2img", "--level", "quick"]) == ExitCode.OK, capsys.readouterr().out
    assert main(["test", "music", "--level", "skip"]) == ExitCode.OK, capsys.readouterr().out

    listed = (await fetch(client, f"{BASE}/v1/models")).json()["data"]
    music = (await fetch(client, f"{BASE}/v1/models/music")).json()

    # Every Workflow is still listed (served); only the skipped one is untested. The
    # others were set up before test levels were recorded: unknown, not untested.
    assert {m["id"]: m["untested"] for m in listed} == {
        "caption": False,
        "clip": False,
        "edit": False,
        "music": True,
        "txt2img": False,
    }
    assert music["untested"] is True


async def test_an_invalid_workflow_is_skipped_with_a_logged_error_and_others_are_served(
    project: Path, fake_comfy: FakeComfy, caplog: pytest.LogCaptureFixture
) -> None:
    broken = add_workflow(project, "broken")
    data = read_mapping(broken)
    data["params"]["width"]["binds"] = [{"to": "99.width"}]
    write_mapping(broken, data)
    (project / "workflows" / "unreadable").mkdir()
    (project / "workflows" / "unreadable" / "mapping.json").write_text("{not json")

    gateway = Gateway(Config.load(project))
    with caplog.at_level(logging.ERROR):
        gateway.start()
        assert gateway.wait_ready(30)
    try:
        async with sdk(gateway) as client:
            models = [m.id async for m in client.models.list()]
            image = await client.images.generate(model="txt2img", prompt="a cat")
    finally:
        gateway.close()

    assert "broken" not in models
    assert "unreadable" not in models
    assert "txt2img" in models
    assert image.data
    skipped = [r.getMessage() for r in caplog.records if "skipped" in r.getMessage()]
    assert any("broken" in m for m in skipped)
    assert any("unreadable" in m for m in skipped)


async def test_503_while_comfyui_is_down_until_it_comes_up(
    project: Path, fake_comfy_launcher: FakeComfy
) -> None:
    append_env(project, COMFY_AUTOSTART="false")
    gateway = Gateway(Config.load(project))
    gateway.start()
    try:
        async with sdk(gateway) as client:
            with pytest.raises(openai.APIStatusError) as refused:
                await client.models.list()
            assert refused.value.status_code == 503
            assert fake_comfy_launcher.pid is None  # autostart is off

            fake_comfy_launcher.start()
            assert gateway.wait_ready(30)
            models = [m.id async for m in client.models.list()]
    finally:
        gateway.close()

    assert "txt2img" in models


async def test_503_when_comfyui_goes_down_after_start(
    gateway: Gateway, client: AsyncOpenAI, fake_comfy: FakeComfy
) -> None:
    fake_comfy.stop()

    with pytest.raises(openai.APIStatusError) as refused:
        await client.images.generate(model="txt2img", prompt="a cat")

    assert refused.value.status_code == 503


async def test_images_generations_with_size_n_and_extra_params(
    client: AsyncOpenAI, fake_comfy: FakeComfy
) -> None:
    result = await client.images.generate(
        model="txt2img",
        prompt="a red fox",
        size="128x64",
        n=2,
        response_format="b64_json",
        extra_body={"steps": 3, "seed": 42},
    )

    assert len(result.data or []) == 2
    for image in result.data or []:
        info = probe(base64.b64decode(image.b64_json or ""))
        assert (info.format, info.width, info.height) == ("png", 128, 64)
    (prompt,) = [r["json"]["prompt"] for r in fake_comfy.requests("/prompt") if "json" in r]
    assert prompt["5"]["inputs"]["batch_size"] == 2
    assert prompt["3"]["inputs"]["seed"] == 42
    assert prompt["3"]["inputs"]["steps"] == 3
    assert prompt["6"]["inputs"]["text"] == "a red fox"


async def test_n_without_a_batch_param_runs_jobs_with_successive_seeds(
    client: AsyncOpenAI, project: Path, fake_comfy: FakeComfy
) -> None:
    data = await client.images.edit(
        model="edit",
        image=[("a.png", PNG, "image/png"), ("b.png", PNG, "image/png")],
        prompt="make it night",
        n=3,
        extra_body={"seed": 7},
    )

    assert len(data.data or []) == 3
    seeds = [r["json"]["prompt"]["30"]["inputs"]["seed"] for r in fake_comfy.requests("/prompt")]
    assert seeds == [7, 8, 9]


async def test_response_format_url_serves_the_file(client: AsyncOpenAI) -> None:
    result = await client.images.generate(model="txt2img", prompt="a cat", size="64x64")

    url = (result.data or [])[0].url or ""
    assert url.startswith(f"{BASE}/files/")
    response = await fetch(client, url)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert probe(response.content).width == 64


async def test_files_outside_the_outputs_are_not_served(client: AsyncOpenAI, project: Path) -> None:
    (project / "data").mkdir(exist_ok=True)
    (project / "data" / "secret.txt").write_text("no")

    for path in ("../secret.txt", "..%2Fsecret.txt", "../../.env"):
        response = await fetch(client, f"{BASE}/files/{path}")
        assert response.status_code == 404


async def test_images_edits_takes_several_images_and_maps_them_in_order(
    client: AsyncOpenAI, fake_comfy: FakeComfy
) -> None:
    other = PNG.replace(b"IEND", b"IEND", 1) + b"\x00"  # different bytes, same image

    result = await client.images.edit(
        model="edit",
        image=[("one.png", PNG, "image/png"), ("two.png", other, "image/png")],
        prompt="swap them",
        response_format="b64_json",
    )

    assert (result.data or [])[0].b64_json
    (prompt,) = [r["json"]["prompt"] for r in fake_comfy.requests("/prompt")]
    first, second = prompt["10"]["inputs"]["image"], prompt["11"]["inputs"]["image"]
    assert first != second
    assert prompt["20"]["inputs"]["text"] == "swap them"


async def test_audio_speech_runs_an_audio_workflow(client: AsyncOpenAI) -> None:
    speech = await client.audio.speech.create(
        model="music",
        input="lo-fi piano",
        voice="alloy",
        extra_body={"duration": 3},
    )

    info = probe(speech.content)
    assert info.format == "flac"
    assert info.duration == pytest.approx(3, abs=0.01)


@pytest.mark.filterwarnings("ignore:The Sora API:DeprecationWarning")
async def test_videos_are_async_with_status_and_content(client: AsyncOpenAI) -> None:
    video = await client.videos.create(
        model="clip",  # pyright: ignore[reportArgumentType]
        prompt="a wave breaking",
        seconds="2",  # pyright: ignore[reportArgumentType]
        size="64x48",  # pyright: ignore[reportArgumentType]
    )
    assert video.status in ("queued", "in_progress", "completed")

    deadline = time.monotonic() + 30
    while video.status != "completed" and time.monotonic() < deadline:
        video = await client.videos.retrieve(video.id)
        assert video.status != "failed"
    content = await client.videos.download_content(video.id)

    assert video.progress == 100
    info = probe(content.content)
    assert (info.format, info.width, info.height) == ("mp4", 64, 48)
    assert info.duration == pytest.approx(2, abs=0.01)


async def test_chat_completions_runs_a_text_workflow_with_an_image(
    client: AsyncOpenAI, fake_comfy: FakeComfy
) -> None:
    data_url = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"

    reply = await client.chat.completions.create(
        model="caption",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in the picture?"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )

    assert (reply.choices[0].message.content or "").startswith("caption: What is in the picture?")
    assert len(fake_comfy.requests("/upload/image")) == 1


async def test_endpoints_refuse_models_of_the_wrong_kind_and_unknown_models(
    client: AsyncOpenAI,
) -> None:
    with pytest.raises(openai.BadRequestError):
        await client.chat.completions.create(
            model="txt2img", messages=[{"role": "user", "content": "hi"}]
        )
    with pytest.raises(openai.BadRequestError):
        await client.audio.speech.create(model="txt2img", input="hi", voice="alloy")
    with pytest.raises(openai.NotFoundError):
        await client.images.generate(model="nope", prompt="a cat")
    with pytest.raises(openai.BadRequestError, match="unknown parameter colour"):
        await client.images.generate(model="txt2img", prompt="a", extra_body={"colour": 1})
    with pytest.raises(openai.BadRequestError, match="steps"):
        await client.images.generate(model="txt2img", prompt="a", extra_body={"steps": 0})


async def test_each_job_has_its_own_log(client: AsyncOpenAI, project: Path) -> None:
    await client.images.generate(model="txt2img", prompt="a cat", size="64x64")

    (log,) = (project / "data" / "outputs").glob("*/*/job.log")
    text = log.read_text()
    assert "submitted" in text
    assert "success" in text
    record = json.loads((log.parent / "job.json").read_text())
    assert record["prompt_id"] in text


async def test_an_api_job_records_its_seconds_and_cost_params(
    client: AsyncOpenAI, project: Path
) -> None:
    await client.images.generate(model="txt2img", prompt="a cat", size="64x64")

    (record,) = (project / "data" / "outputs").glob("*/*/job.json")
    job = json.loads(record.read_text())
    assert job["seconds"] >= 0
    # The txt2img fixture's steps default is 20.
    assert job["cost"] == {"width": 64, "height": 64, "steps": 20}


@pytest.mark.parametrize(
    ("base", "headers"),
    [
        ("http://evil.example", {}),
        (BASE, {"Origin": "http://evil.example"}),
    ],
    ids=["host", "origin"],
)
async def test_without_a_key_every_route_refuses_a_non_loopback_host_or_origin(
    gateway: Gateway, base: str, headers: dict[str, str]
) -> None:
    app = create_app(gateway)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=base, headers=headers
    ) as http:
        models = await http.get("/v1/models")
        files = await http.get("/files/nothing.png")
        page = await http.get("/ui")
        allowed = await http.get(f"{BASE}/v1/models", headers={"Origin": "http://localhost:3000"})

    assert models.status_code == 421
    assert files.status_code == 421
    assert page.status_code == 421
    assert allowed.status_code == 200


async def test_with_a_key_every_route_needs_the_bearer_key(
    project: Path, fake_comfy: FakeComfy
) -> None:
    append_env(project, GATEWAY_API_KEY="s3cret-key")
    gateway = Gateway(Config.load(project))
    gateway.start()
    assert gateway.wait_ready(30)
    try:
        async with sdk(gateway, api_key="s3cret-key") as good:
            result = await good.images.generate(model="txt2img", prompt="a", size="64x64")
            assert [m.id async for m in good.models.list()]
            assert (await fetch(good, (result.data or [])[0].url or "")).status_code == 200
        async with sdk(gateway, api_key="wrong") as bad:
            with pytest.raises(openai.AuthenticationError):
                await bad.models.list()
            with pytest.raises(openai.AuthenticationError):
                await bad.images.generate(model="txt2img", prompt="a")
            assert (await fetch(bad, (result.data or [])[0].url or "")).status_code == 401
            # The static page and its Fixtures load without the key; the page then asks
            # for it. Nothing else under /ui is open.
            assert (await fetch(bad, f"{BASE}/ui")).status_code == 200
            assert (await fetch(bad, f"{BASE}/ui/fixtures/image.png")).status_code == 200
            assert (await fetch(bad, f"{BASE}/ui/fixtures/x.json")).status_code == 401
            assert (await fetch(bad, f"{BASE}/v1/models/txt2img")).status_code == 401
    finally:
        gateway.close()


# -- the test page (/ui) and what it relies on ---------------------------------------


async def http_client(gateway: Gateway, **headers: str) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(gateway))
    return httpx.AsyncClient(transport=transport, base_url=BASE, headers=headers, timeout=60)


def data_url(content: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode()}"


async def test_ui_serves_the_test_page_and_the_bundled_fixtures(gateway: Gateway) -> None:
    async with await http_client(gateway) as http:
        page = await http.get("/ui")
        image = await http.get("/ui/fixtures/image.png")
        audio = await http.get("/ui/fixtures/audio.wav")
        other = await http.get("/ui/fixtures/job.json")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "<title>comfy-gateway test page</title>" in page.text
    assert (image.status_code, image.headers["content-type"]) == (200, "image/png")
    assert image.content == PNG
    assert audio.status_code == 200
    assert other.status_code == 404


async def test_model_detail_has_params_outputs_and_prompt_guide(client: AsyncOpenAI) -> None:
    edit = (await fetch(client, f"{BASE}/v1/models/edit")).json()
    music = (await fetch(client, f"{BASE}/v1/models/music")).json()
    retrieved = await client.models.retrieve("txt2img")

    # The OpenAI fields are still there, next to the Workflow's description.
    assert {k: edit[k] for k in ("id", "object", "owned_by", "kind")} == {
        "id": "edit",
        "object": "model",
        "owned_by": "comfy-gateway",
        "kind": "image_edit",
    }
    assert edit["untested"] is False
    properties = edit["params"]["properties"]
    assert properties["prompt"]["type"] == "string"
    assert properties["image_1"]["x-param-type"] == "image"
    assert properties["image_1"]["type"] == "string"
    assert "x-param-type" not in properties["prompt"]
    assert edit["outputs"] == [{"name": "image", "type": "image"}]
    assert "prompt_guide" in edit
    assert music["outputs"][0]["type"] == "audio"
    assert retrieved.id == "txt2img"


async def test_the_page_runs_every_kind_through_its_route_with_media_as_data_urls(
    gateway: Gateway, fake_comfy: FakeComfy
) -> None:
    """What the page sends: JSON bodies, media Params by name as data: URLs."""
    image = data_url(PNG)
    async with await http_client(gateway) as http:
        edited = await http.post(
            "/v1/images/edits",
            json={
                "model": "edit",
                "prompt": "swap them",
                "response_format": "url",
                "image_1": image,
                "image_2": image,
                "seed": 7,
            },
        )
        speech = await http.post("/v1/audio/speech", json={"model": "music", "input": "drums"})
        caption = await http.post(
            "/v1/chat/completions",
            json={
                "model": "caption",
                "messages": [{"role": "user", "content": "describe"}],
                "image": image,
            },
        )
        video = (await http.post("/v1/videos", json={"model": "clip", "prompt": "waves"})).json()
        deadline = time.monotonic() + 30
        while video["status"] != "completed" and time.monotonic() < deadline:
            video = (await http.get(f"/v1/videos/{video['id']}")).json()
            assert video["status"] != "failed"
        content = await http.get(f"/v1/videos/{video['id']}/content")
        shown = await http.get(edited.json()["data"][0]["url"])

    assert edited.status_code == 200, edited.text
    assert edited.json()["seed"] == 7
    assert shown.status_code == 200
    assert len(fake_comfy.requests("/upload/image")) == 1  # the same image, stored once
    assert speech.status_code == 200
    assert int(speech.headers["X-Seed"]) >= 0
    assert caption.status_code == 200, caption.text
    assert caption.json()["seed"] is None  # no seed Param: nothing to report
    assert isinstance(video["seed"], int)
    assert content.status_code == 200
