"""Models in `cg setup`: matching loader options, resolving URLs, verified downloads, Manifest."""

import http.server
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy, FakeDisk, FakeNvidiaSmi

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    with (project_dir / ".env").open("a") as env:
        env.write(f"COMFY_ROOT={fake_comfy.root}\n")
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def saved_graph(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "workflow.json").read_text())


def manifest(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "manifest.json").read_text())


def catalog(project: Path, *entries: dict[str, Any]) -> None:
    """The Project's own Catalog entries, consulted before the bundled Catalog."""
    (project / "catalog.json").write_text(json.dumps({"models": list(entries)}))


def test_a_model_present_under_an_alternative_name_is_reused_not_downloaded(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = fake_internet.hf_file("Comfy-Org/sd15", CHECKPOINT, b"sd15 weights")
    catalog(
        project,
        {
            "filename": CHECKPOINT,
            "dest": "checkpoints",
            "url": fake_internet.hf_url(file),
            "sha256": file.sha256,
            "size": file.size,
            "alt": ["sd15-emaonly.safetensors"],
        },
    )
    fake_comfy.add_model("checkpoints", "SD1.5/sd15-emaonly.safetensors")

    code = main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "REUSED") == [
        f"REUSED {CHECKPOINT} as=SD1.5/sd15-emaonly.safetensors node=4.ckpt_name"
    ]
    assert saved_graph(project, "txt2img")["4"]["inputs"]["ckpt_name"] == (
        "SD1.5/sd15-emaonly.safetensors"
    )
    assert not fake_internet.requests_to("/hf/")
    assert not fake_internet.cdn_requests
    entry = manifest(project, "txt2img")["models"][0]
    assert entry["filename"] == CHECKPOINT
    assert entry["url"] == fake_internet.hf_url(file)
    assert entry["binds"] == ["4.ckpt_name"]


WEIGHTS = bytes(range(256)) * 64


def catalog_checkpoint(project: Path, net: FakeInternet, **options: Any) -> Any:
    file = net.hf_file("Comfy-Org/sd15", CHECKPOINT, WEIGHTS, **options)
    catalog(
        project,
        {
            "filename": CHECKPOINT,
            "dest": "checkpoints",
            "url": net.hf_url(file),
            "sha256": file.sha256,
            "size": file.size,
        },
    )
    return file


def test_models_bigger_than_the_free_disk_stop_setup_before_any_download(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_disk: FakeDisk,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet)
    fake_disk.free = file.size - 1

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "NO_SPACE") == [f"NO_SPACE txt2img need={file.size} free={file.size - 1}"]
    assert not lines(out, "CONFIRM")
    assert not fake_internet.cdn_requests
    assert not (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).exists()


def test_tests_see_a_roomy_disk_whatever_this_machine_has_free(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    fake_disk: FakeDisk,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet)

    main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert lines(out, "PLAN") == [f"PLAN txt2img models=1 bytes={file.size} free={fake_disk.free}"]


def test_missing_models_are_planned_and_wait_for_confirmation(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet)

    code = main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_CONFIRMATION, out
    assert lines(out, "MISSING_MODEL") == [
        f"MISSING_MODEL {CHECKPOINT} dest=checkpoints url={fake_internet.hf_url(file)} "
        f"size={file.size} sha256={file.sha256}"
    ]
    assert lines(out, "PLAN")[0].startswith(f"PLAN txt2img models=1 bytes={file.size} free=")
    assert lines(out, "CONFIRM")
    assert not fake_internet.cdn_requests
    assert not (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).exists()


def test_a_broken_download_resumes_and_lands_once_its_hash_matches(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet, cut_after=5000)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    landed = fake_comfy.root / "models" / "checkpoints" / CHECKPOINT
    assert landed.read_bytes() == WEIGHTS
    ranges = [r.headers.get("Range") for r in fake_internet.cdn_requests if r.method == "GET"]
    assert ranges[-1] == "bytes=5000-"
    assert lines(out, "DOWNLOADED")[0].startswith(f"DOWNLOADED {CHECKPOINT} path=")
    assert out.splitlines()[-1].startswith("READY txt2img")
    entry = manifest(project, "txt2img")["models"][0]
    assert entry["sha256"] == file.sha256
    assert entry["size"] == file.size
    assert entry["dest"] == "checkpoints"


def test_a_partial_file_left_by_an_earlier_run_is_resumed(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    part = fake_comfy.root / "models" / "checkpoints" / f"{CHECKPOINT}.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(WEIGHTS[:1234])

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    assert code == ExitCode.OK, capsys.readouterr().out
    gets = [r for r in fake_internet.cdn_requests if r.method == "GET"]
    assert [r.headers.get("Range") for r in gets] == ["bytes=1234-"]
    assert (part.parent / CHECKPOINT).read_bytes() == WEIGHTS
    assert not part.exists()


def test_a_download_whose_hash_does_not_match_never_lands(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet, corrupt=True)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "HASH_MISMATCH")
    folder = fake_comfy.root / "models" / "checkpoints"
    assert not folder.exists() or list(folder.iterdir()) == []
    assert not lines(out, "READY")


def test_a_gated_file_without_a_token_stops_with_missing_secret_and_the_licence_link(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet, gated=True)

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.MISSING_SECRET, out
    [line] = lines(out, "MISSING_SECRET")
    assert line.startswith(
        f"MISSING_SECRET HF_TOKEN file={CHECKPOINT} url={fake_internet.url}/hf/Comfy-Org/sd15 "
    )
    assert not fake_internet.cdn_requests
    assert manifest(project, "txt2img")["models"][0]["gated"] == (
        f"{fake_internet.url}/hf/Comfy-Org/sd15"
    )


def test_hf_token_from_env_unlocks_a_gated_file_and_is_never_sent_to_another_host(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet, gated=True)
    with (project / ".env").open("a") as env:
        env.write(f"HF_TOKEN={fake_internet.hf_token}\n")

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert fake_internet.hf_token not in out
    hf = fake_internet.requests_to("/hf/Comfy-Org/sd15/resolve/")
    assert hf
    assert all(r.headers.get("Authorization") == f"Bearer {fake_internet.hf_token}" for r in hf)
    assert fake_internet.cdn_requests
    assert all("Authorization" not in r.headers for r in fake_internet.cdn_requests)


def test_civitai_downloads_use_civitai_token_from_env_and_ask_for_it_when_missing(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = fake_internet.civitai_model("1234", WEIGHTS)
    setup = ["setup", str(FIXTURES / "txt2img.json"), "--yes", "--model", f"{CHECKPOINT}={url}"]

    code = main(setup)

    out = capsys.readouterr().out
    assert code == ExitCode.MISSING_SECRET, out
    [line] = lines(out, "MISSING_SECRET")
    assert line.startswith(f"MISSING_SECRET CIVITAI_TOKEN file={CHECKPOINT} url={url} ")
    assert all("Authorization" not in r.headers for r in fake_internet.requests_to("/civitai/"))

    with (project / ".env").open("a") as env:
        env.write(f"CIVITAI_TOKEN={fake_internet.civitai_token}\n")
    code = main(setup)

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert fake_internet.civitai_token not in out
    assert (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).read_bytes() == WEIGHTS
    assert all(
        "Authorization" not in r.headers
        for r in fake_internet.requests
        if not r.path.startswith("/civitai/")
    )


def test_hugging_face_search_candidates_are_listed_for_the_user_to_choose(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = fake_internet.hf_file("Comfy-Org/sd15-archive", CHECKPOINT, WEIGHTS)
    second = fake_internet.hf_file("stabilityai/sd-v1-5", f"weights/{CHECKPOINT}", WEIGHTS[:100])
    fake_internet.hf_file("random-user/sd15-copy", CHECKPOINT, b"untrusted")

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    candidates = lines(out, "CANDIDATE")
    assert len(candidates) == 2
    assert f"repo=Comfy-Org/sd15-archive path={CHECKPOINT} size={first.size} " in candidates[0]
    assert f"sha256={first.sha256}" in candidates[0]
    assert (
        f"repo=stabilityai/sd-v1-5 path=weights/{CHECKPOINT} size={second.size}" in (candidates[1])
    )
    assert "random-user" not in out
    assert lines(out, "CHOOSE")[0].startswith(f"CHOOSE {CHECKPOINT} candidates=2 ")
    assert not fake_internet.cdn_requests

    url = candidates[0].split(" url=")[1]
    code = main(
        ["setup", str(FIXTURES / "txt2img.json"), "--yes", "--model", f"{CHECKPOINT}={url}"]
    )

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert (fake_comfy.root / "models" / "checkpoints" / CHECKPOINT).read_bytes() == WEIGHTS
    entry = manifest(project, "txt2img")["models"][0]
    assert entry["url"] == url
    assert entry["sha256"] == first.sha256


def test_a_model_no_source_can_resolve_is_reported_with_where_to_put_a_url(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    [line] = lines(out, "UNRESOLVED")
    assert line.startswith(f"UNRESOLVED {CHECKPOINT} dest=checkpoints ")
    assert "workflows/txt2img/manifest.json" in line
    assert (project / "workflows" / "txt2img" / "manifest.json").exists()


def test_from_manifest_recreates_the_models_in_an_empty_install(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet)
    assert main(["setup", str(FIXTURES / "txt2img.json"), "--yes"]) == ExitCode.OK
    (project / "catalog.json").unlink()
    landed = fake_comfy.root / "models" / "checkpoints" / CHECKPOINT
    landed.unlink()  # an empty fixture install: same Project folder, no models
    capsys.readouterr()

    code = main(["setup", "--from-manifest", "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert landed.read_bytes() == WEIGHTS
    assert lines(out, "DOWNLOADED")
    assert lines(out, "RECREATED") == ["RECREATED txt2img models=1"]
    assert manifest(project, "txt2img")["models"][0]["sha256"] == file.sha256

    code = main(["setup", "--from-manifest", "--verify-existing"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "VERIFIED")[0].startswith(f"VERIFIED {CHECKPOINT} ")
    assert not lines(out, "DOWNLOADED")


def test_cg_models_lists_each_workflows_models_and_verifies_them(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = catalog_checkpoint(project, fake_internet)
    assert main(["setup", str(FIXTURES / "txt2img.json"), "--yes"]) == ExitCode.OK
    landed = fake_comfy.root / "models" / "checkpoints" / CHECKPOINT
    capsys.readouterr()

    code = main(["models"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "MODEL") == [
        f"MODEL {CHECKPOINT} workflow=txt2img dest=checkpoints present=yes "
        f"path={landed.as_posix()} size={file.size} sha256={file.sha256} "
        f"url={fake_internet.hf_url(file)}"
    ]

    code = main(["models", "txt2img", "--verify"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "VERIFIED")[0].startswith(f"VERIFIED {CHECKPOINT} ")

    landed.write_bytes(b"tampered")
    code = main(["models", "--verify"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "HASH_MISMATCH")[0].startswith(f"HASH_MISMATCH {CHECKPOINT} path=")

    landed.unlink()
    code = main(["models"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "MISSING_MODEL") == [
        f"MISSING_MODEL {CHECKPOINT} workflow=txt2img dest=checkpoints "
        f'fix="cg setup --from-manifest txt2img"'
    ]
    assert main(["models", "nope"]) == ExitCode.ERROR


def test_verify_existing_reports_a_present_file_whose_hash_differs(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    fake_comfy.add_model("checkpoints", CHECKPOINT, b"something else")

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--verify-existing"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "HASH_MISMATCH")[0].startswith(f"HASH_MISMATCH {CHECKPOINT} path=")


@pytest.fixture
def remote_comfy(fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The fake ComfyUI as if on another machine: `http://comfy.invalid` through an HTTP proxy."""
    target = fake_comfy.url
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    class Forward(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path)
            try:
                with direct.open(f"{target}{path.path}?{path.query}", timeout=10) as reply:
                    status, body = reply.status, reply.read()
            except urllib.error.HTTPError as error:
                status, body = error.code, error.read()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Forward)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.server_address[1]}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    # urlopen caches an opener with the proxies it read. Restoring it together with the
    # env vars keeps one built during teardown (FakeComfy.stop polls) out of later tests.
    monkeypatch.setattr(urllib.request, "_opener", None)
    try:
        yield "http://comfy.invalid:8188"
    finally:
        proxy.shutdown()


def test_downloads_are_disabled_when_comfyui_is_remote(
    project: Path,
    remote_comfy: str,
    fake_internet: FakeInternet,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_checkpoint(project, fake_internet)
    with (project / ".env").open("a") as env:
        env.write(f"COMFY_URL={remote_comfy}\n")

    code = main(["setup", str(FIXTURES / "txt2img.json"), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR, out
    assert lines(out, "MISSING_MODEL")
    assert lines(out, "REMOTE")[0].startswith(f"REMOTE {remote_comfy} disabled=download note=")
    assert not fake_internet.cdn_requests


def test_vram_is_rated_against_the_gpu_and_min_vram_gb_overrides_the_estimate(
    project: Path,
    fake_comfy: FakeComfy,
    fake_nvidia_smi: FakeNvidiaSmi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_comfy.add_model("checkpoints", CHECKPOINT)
    assert main(["setup", str(FIXTURES / "txt2img.json")]) == ExitCode.OK
    assert lines(capsys.readouterr().out, "VRAM") == ["VRAM txt2img need_gb=0 gpu_gb=24 rating=ok"]
    path = project / "workflows" / "txt2img" / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "min_vram_gb": 30}))

    assert main(["setup", str(FIXTURES / "txt2img.json")]) == ExitCode.OK
    assert lines(capsys.readouterr().out, "VRAM") == [
        "VRAM txt2img need_gb=30 gpu_gb=24 rating=tight"
    ]

    path.write_text(json.dumps({**json.loads(path.read_text()), "min_vram_gb": 48}))
    code = main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out  # a warning, never a block
    assert lines(out, "VRAM") == ["VRAM txt2img need_gb=48 gpu_gb=24 rating=insufficient"]


def test_the_bundled_catalog_resolves_known_models_through_hf_endpoint(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["4"]["inputs"]["ckpt_name"] = "ace_step_1.5_turbo_aio.safetensors"
    source = tmp_path / "ace.json"
    source.write_text(json.dumps(graph))

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_CONFIRMATION, out
    [line] = lines(out, "MISSING_MODEL")
    assert line.startswith(
        "MISSING_MODEL ace_step_1.5_turbo_aio.safetensors dest=checkpoints "
        f"url={fake_internet.url}/hf/"
    )
    assert "sha256=67b0f4" in line


def test_a_missing_pickle_model_never_reaches_the_models_folder_without_an_approval(
    project: Path,
    fake_comfy: FakeComfy,
    fake_internet: FakeInternet,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["4"]["inputs"]["ckpt_name"] = "sd15.ckpt"
    source = tmp_path / "pickled.json"
    source.write_text(json.dumps(graph))
    file = fake_internet.hf_file("Comfy-Org/sd15", "sd15.ckpt", WEIGHTS)
    catalog(
        project,
        {"filename": "sd15.ckpt", "dest": "checkpoints", "url": fake_internet.hf_url(file)},
    )

    code = main(["setup", str(source), "--yes"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_APPROVAL, out
    assert lines(out, "NEEDS_APPROVAL")[0].startswith(
        f"NEEDS_APPROVAL sd15.ckpt reason=pickle sha256={file.sha256} "
    )
    assert not list((fake_comfy.root / "models").rglob("sd15.ckpt*"))
