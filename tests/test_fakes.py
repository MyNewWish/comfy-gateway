"""The fakes later slices test against: each is exercised through its own surface."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import shutil
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from comfy_gateway.config import Config
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy, FakeNvidiaSmi, InternetBlocked

WORKFLOW: dict[str, Any] = {
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd15.safetensors"}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 96, "height": 48, "batch_size": 1}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["4", 1]}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 1,
            "steps": 4,
            "cfg": 7.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    },
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "cg/test", "images": ["8", 0]}},
}


def get_json(url: str, **headers: str) -> Any:
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def post_json(url: str, body: Any) -> Any:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read() or b"null")


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


async def run_prompt(fake: FakeComfy, prompt: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Submit over HTTP and follow the websocket until the prompt finishes."""
    async with (
        aiohttp.ClientSession() as session,
        session.ws_connect(f"{fake.url}/ws?clientId=test-client") as ws,
    ):
        async with session.post(
            f"{fake.url}/prompt", json={"prompt": prompt, "client_id": "test-client"}
        ) as response:
            prompt_id = (await response.json())["prompt_id"]
        messages: list[dict[str, Any]] = []
        async for msg in ws:
            message = json.loads(msg.data)
            messages.append(message)
            if message["type"] in ("execution_success", "execution_interrupted"):
                break
        return prompt_id, messages


class TestFakeComfy:
    def test_launcher_script_starts_it(self, fake_comfy_launcher: FakeComfy) -> None:
        assert not fake_comfy_launcher.is_up()

        fake_comfy_launcher.start()

        stats = get_json(f"{fake_comfy_launcher.url}/system_stats")
        assert stats["devices"][0]["type"] == "cuda"
        assert fake_comfy_launcher.requests("/system_stats")

    def test_loader_options_list_the_model_files_present(self, fake_comfy: FakeComfy) -> None:
        fake_comfy.add_model("checkpoints", "sd15.safetensors")
        fake_comfy.add_model("checkpoints", "sdxl/base.safetensors")

        info = get_json(f"{fake_comfy.url}/object_info/CheckpointLoaderSimple")

        options = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        assert options == ["sd15.safetensors", "sdxl/base.safetensors"]
        assert get_json(f"{fake_comfy.url}/models/checkpoints") == options
        assert "vae" in get_json(f"{fake_comfy.url}/models")

    async def test_prompt_runs_with_progress_and_outputs(self, fake_comfy: FakeComfy) -> None:
        prompt_id, messages = await run_prompt(fake_comfy, WORKFLOW)

        types = [m["type"] for m in messages]
        assert types[0] == "status"
        assert "progress" in types
        assert types[-1] == "execution_success"
        history = get_json(f"{fake_comfy.url}/history/{prompt_id}")[prompt_id]
        assert history["status"]["completed"] is True
        (image,) = history["outputs"]["9"]["images"]
        assert image["subfolder"] == "cg"
        async with (
            aiohttp.ClientSession() as session,
            session.get(
                f"{fake_comfy.url}/view",
                params={"filename": image["filename"], "subfolder": "cg", "type": "output"},
            ) as response,
        ):
            assert png_size(await response.read()) == (96, 48)

    async def test_a_different_seed_changes_the_output(self, fake_comfy: FakeComfy) -> None:
        other = json.loads(json.dumps(WORKFLOW))
        other["3"]["inputs"]["seed"] = 2

        outputs = []
        for prompt in (WORKFLOW, other, WORKFLOW):
            prompt_id, _ = await run_prompt(fake_comfy, prompt)
            image = get_json(f"{fake_comfy.url}/history/{prompt_id}")[prompt_id]["outputs"]["9"]
            path = fake_comfy.root / "output" / "cg" / image["images"][0]["filename"]
            outputs.append(path.read_bytes())

        assert outputs[0] != outputs[1]
        assert outputs[0] == outputs[2]

    def test_unknown_node_class_is_rejected_like_comfyui(self, fake_comfy: FakeComfy) -> None:
        prompt = {**WORKFLOW, "10": {"class_type": "SomePackNode", "inputs": {}}}

        with pytest.raises(urllib.error.HTTPError) as error:
            post_json(f"{fake_comfy.url}/prompt", {"prompt": prompt})

        assert error.value.code == 400
        body = json.loads(error.value.read())
        assert body["error"]["type"] == "invalid_prompt"
        assert "SomePackNode" in body["error"]["message"]

    async def test_uploads_are_stored_and_recorded(self, fake_comfy: FakeComfy) -> None:
        async def upload(content: bytes) -> dict[str, Any]:
            form = aiohttp.FormData()
            form.add_field("image", content, filename="ref.png")
            form.add_field("subfolder", "cg")
            form.add_field("overwrite", "false")
            async with (
                aiohttp.ClientSession() as session,
                session.post(f"{fake_comfy.url}/upload/image", data=form) as response,
            ):
                return await response.json()

        first = await upload(b"one")
        again = await upload(b"one")
        different = await upload(b"two")

        assert first == again == {"name": "ref.png", "subfolder": "cg", "type": "input"}
        assert different["name"] == "ref (1).png"
        assert (fake_comfy.root / "input" / "cg" / "ref.png").read_bytes() == b"one"
        assert len(fake_comfy.requests("/upload/image")) == 3

    async def test_interrupt_stops_the_running_prompt(self, fake_comfy: FakeComfy) -> None:
        fake_comfy.configure(exec_delay=0.3)
        async with (
            aiohttp.ClientSession() as session,
            session.ws_connect(f"{fake_comfy.url}/ws?clientId=c") as ws,
        ):
            await session.post(
                f"{fake_comfy.url}/prompt", json={"prompt": WORKFLOW, "client_id": "c"}
            )
            async for msg in ws:
                if json.loads(msg.data)["type"] == "executing":
                    break
            await session.post(f"{fake_comfy.url}/interrupt", json={})
            async for msg in ws:
                if json.loads(msg.data)["type"] == "execution_interrupted":
                    break

        assert fake_comfy.requests("/interrupt")

    def test_stall_makes_it_busy_rather_than_down(self, fake_comfy: FakeComfy) -> None:
        fake_comfy.configure(stall=True)

        with pytest.raises((TimeoutError, urllib.error.URLError)):
            urllib.request.urlopen(f"{fake_comfy.url}/system_stats", timeout=0.5)

    def test_manager_reboot_relaunches_the_process(self, fake_comfy: FakeComfy) -> None:
        before = fake_comfy.pid

        post_json(f"{fake_comfy.url}/manager/reboot", {})
        deadline = time.monotonic() + 20
        while fake_comfy.pid in (before, None) and time.monotonic() < deadline:
            time.sleep(0.05)
        fake_comfy.wait_until_up()

        assert fake_comfy.pid != before
        assert fake_comfy.requests("/manager/reboot")

    def test_files_caught_mid_write_by_a_relaunching_process_read_as_not_there_yet(
        self, tmp_path: Path
    ) -> None:
        # A relaunched fake truncates its pid file before writing it and appends
        # each request line in pieces; a test polling at that moment must not crash.
        fake = FakeComfy(tmp_path, 1, tmp_path / "launcher")
        (tmp_path / "fake_comfy.pid").write_text("")
        (tmp_path / "fake_requests.jsonl").write_text('{"path": "/a"}\n{"path": "/')

        assert fake.pid is None
        assert fake.requests() == [{"path": "/a"}]

    def test_stop_takes_it_down(self, fake_comfy: FakeComfy) -> None:
        fake_comfy.stop()

        assert not fake_comfy.is_up()


class TestFakeInternet:
    def test_hf_head_gives_size_and_sha256_without_downloading(
        self, fake_internet: FakeInternet
    ) -> None:
        file = fake_internet.hf_file("org/model", "vae/ae.safetensors", b"x" * 100)
        request = urllib.request.Request(fake_internet.hf_url(file), method="HEAD")

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args: Any, **kwargs: Any) -> None:
                return None

        opener = urllib.request.build_opener(NoRedirect)
        with pytest.raises(urllib.error.HTTPError) as response:
            opener.open(request)

        assert response.value.code == 302
        assert response.value.headers["X-Linked-Size"] == "100"
        assert (
            response.value.headers["X-Linked-Etag"] == f'"{hashlib.sha256(b"x" * 100).hexdigest()}"'
        )

    def test_hf_gated_file_needs_the_token(self, fake_internet: FakeInternet) -> None:
        file = fake_internet.hf_file("org/model", "m.safetensors", b"weights", gated=True)

        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(fake_internet.hf_url(file))

        assert denied.value.code == 401
        assert denied.value.headers["X-Error-Code"] == "GatedRepo"

    async def test_hf_download_redirects_to_another_host(self, fake_internet: FakeInternet) -> None:
        file = fake_internet.hf_file("org/model", "m.safetensors", b"weights", gated=True)
        auth = {"Authorization": f"Bearer {fake_internet.hf_token}"}

        async with (
            aiohttp.ClientSession() as session,
            session.get(fake_internet.hf_url(file), headers=auth) as response,
        ):
            assert await response.read() == b"weights"

        (cdn,) = fake_internet.cdn_requests
        assert cdn.host == "localhost"
        assert "Authorization" not in cdn.headers

    def test_cdn_records_a_leaked_token(self, fake_internet: FakeInternet) -> None:
        """urllib forwards Authorization across hosts; the fake must make that visible."""
        file = fake_internet.hf_file("org/model", "m.safetensors", b"weights", gated=True)
        request = urllib.request.Request(
            fake_internet.hf_url(file),
            headers={"Authorization": f"Bearer {fake_internet.hf_token}"},
        )

        with urllib.request.urlopen(request) as response:
            response.read()

        (cdn,) = fake_internet.cdn_requests
        assert cdn.headers["Authorization"] == f"Bearer {fake_internet.hf_token}"

    def test_hf_range_requests_resume(self, fake_internet: FakeInternet) -> None:
        file = fake_internet.hf_file("org/model", "big.bin", bytes(range(200)), cut_after=50)
        url = fake_internet.hf_url(file)

        with pytest.raises(http.client.IncompleteRead), urllib.request.urlopen(url) as response:
            response.read()
        request = urllib.request.Request(url, headers={"Range": "bytes=50-"})
        with urllib.request.urlopen(request) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == "bytes 50-199/200"
            assert response.read() == bytes(range(50, 200))

    def test_hf_corrupt_file_fails_its_hash(self, fake_internet: FakeInternet) -> None:
        file = fake_internet.hf_file("org/model", "m.ckpt", b"weights", corrupt=True)

        with urllib.request.urlopen(fake_internet.hf_url(file)) as response:
            assert hashlib.sha256(response.read()).hexdigest() != file.sha256

    def test_hf_api_lists_files_scan_status_and_search(self, fake_internet: FakeInternet) -> None:
        fake_internet.hf_file("org/model", "model.ckpt", b"pickle", scan="unsafe")
        fake_internet.hf_file("org/model", "model.safetensors", b"tensors")
        hf = f"{fake_internet.url}/hf"

        info = get_json(f"{hf}/api/models/org/model?securityStatus=true")
        tree = get_json(f"{hf}/api/models/org/model/tree/main")
        hits = get_json(f"{hf}/api/models?search=model.safetensors&author=org")

        assert {s["rfilename"] for s in info["siblings"]} == {"model.ckpt", "model.safetensors"}
        assert info["securityRepoStatus"]["filesWithIssues"] == [
            {"path": "model.ckpt", "level": "unsafe"}
        ]
        lfs = {entry["path"]: entry["lfs"]["oid"] for entry in tree}
        assert lfs["model.safetensors"] == hashlib.sha256(b"tensors").hexdigest()
        assert hits == [{"id": "org/model", "modelId": "org/model"}]

    def test_github_serves_pinned_zips_and_repo_info(self, fake_internet: FakeInternet) -> None:
        fake_internet.github_repo(
            "someone", "ComfyUI-Pack", "abc123", {"__init__.py": "NODE_CLASS_MAPPINGS = {}\n"}
        )
        base = fake_internet.url

        with urllib.request.urlopen(f"{base}/github/someone/ComfyUI-Pack/archive/abc123.zip") as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        info = get_json(f"{base}/github-api/repos/someone/ComfyUI-Pack")
        commit = get_json(f"{base}/github-api/repos/someone/ComfyUI-Pack/commits/abc123")

        assert archive.namelist() == ["ComfyUI-Pack-abc123/__init__.py"]
        assert info["stargazers_count"] == 100
        assert info["license"] == {"spdx_id": "MIT"}
        assert commit["sha"] == "abc123"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/github/someone/ComfyUI-Pack/archive/other.zip")

    def test_manager_db_and_registry(self, fake_internet: FakeInternet) -> None:
        fake_internet.manager_nodes("https://github.com/someone/ComfyUI-Pack", ["SomePackNode"])
        fake_internet.registry_node("comfyui-pack", name="ComfyUI Pack", status="NodeStatusActive")
        base = fake_internet.url

        node_map = get_json(f"{base}/manager/extension-node-map.json")
        node_list = get_json(f"{base}/manager/custom-node-list.json")
        node = get_json(f"{base}/registry/nodes/comfyui-pack")

        assert node_map["https://github.com/someone/ComfyUI-Pack"][0] == ["SomePackNode"]
        assert (
            node_list["custom_nodes"][0]["reference"] == "https://github.com/someone/ComfyUI-Pack"
        )
        assert node["status"] == "NodeStatusActive"


class TestFakeNvidiaSmi:
    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        exe = shutil.which("nvidia-smi")
        assert exe is not None
        return subprocess.run([exe, *args], capture_output=True, text=True, check=False)

    def test_query_gpu_csv(self, fake_nvidia_smi: FakeNvidiaSmi) -> None:
        result = self.run(
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        )

        assert result.returncode == 0
        assert result.stdout.strip() == "NVIDIA GeForce RTX 4090, 24564, 581.57, 8.9"

    def test_gpus_are_configurable(self, fake_nvidia_smi: FakeNvidiaSmi) -> None:
        fake_nvidia_smi.set_gpus(
            {"name": "NVIDIA GeForce RTX 3060", "memory.total": 12288, "compute_cap": "8.6"},
            {"name": "NVIDIA GeForce RTX 3060", "memory.total": 12288, "compute_cap": "8.6"},
        )

        result = self.run("--query-gpu=index,memory.total", "--format=csv")

        assert result.stdout.splitlines() == [
            "index, memory.total [MiB]",
            "0, 12288 MiB",
            "1, 12288 MiB",
        ]

    def test_driver_failure(self, fake_nvidia_smi: FakeNvidiaSmi) -> None:
        fake_nvidia_smi.fail()

        result = self.run("--query-gpu=name", "--format=csv")

        assert result.returncode == 9
        assert "NVIDIA-SMI has failed" in result.stderr


def test_project_dir_points_config_at_the_fakes(
    project_dir: Path, fake_internet: FakeInternet, fake_comfy: FakeComfy
) -> None:
    config = Config.load(project_dir)

    assert config.hf_endpoint == f"{fake_internet.url}/hf"
    assert config.github_url == f"{fake_internet.url}/github"
    assert config.manager_db_url == f"{fake_internet.url}/manager"
    assert config.registry_url == f"{fake_internet.url}/registry"
    assert config.comfy_url == fake_comfy.url
    assert config.comfy_launcher == str(fake_comfy.launcher)
    assert config.discovery_roots == (project_dir.parent / "discovery",)


class TestNoInternet:
    def test_a_test_cannot_reach_a_host_outside_this_machine(self) -> None:
        # 203.0.113.0/24 is reserved for documentation: the guard must refuse it before any packet.
        with pytest.raises(urllib.error.URLError) as caught:
            urllib.request.urlopen("http://203.0.113.7/model.safetensors", timeout=5)
        assert isinstance(caught.value.reason, InternetBlocked)

    def test_the_fakes_on_this_machine_stay_reachable(self, fake_internet: FakeInternet) -> None:
        try:
            with urllib.request.urlopen(fake_internet.url, timeout=5) as response:
                status = response.status
        except urllib.error.HTTPError as answered:  # any HTTP answer means it was reached
            status = answered.code
        assert status < 500
