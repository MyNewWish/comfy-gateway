"""`cg setup <source>`: Sources become Workflow folders that validate and pass a Test run."""

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.internet import FakeInternet
from fakes.plugin import FakeComfy

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    # These tests are about Sources: the model the fixtures load is already installed.
    fake_comfy.add_model("checkpoints", "v1-5-pruned-emaonly.safetensors")
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def saved_graph(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "workflow.json").read_text())


def test_setup_from_an_api_file_writes_the_workflow_and_passes_a_test_run(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    folder = project / "workflows" / "txt2img"
    assert saved_graph(project, "txt2img") == json.loads((FIXTURES / "txt2img.json").read_text())
    mapping = json.loads((folder / "mapping.json").read_text())
    assert {"prompt", "width", "height", "seed"} <= set(mapping["params"])
    assert lines(out, "PASS")
    assert out.splitlines()[-1].startswith("READY txt2img")
    assert len(fake_comfy.requests("/prompt")) >= 2


def test_ui_and_api_exports_of_the_same_workflow_give_the_same_api_workflow(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", str(FIXTURES / "txt2img.json"), "--name", "from-api"]) == ExitCode.OK
    code = main(["setup", str(FIXTURES / "txt2img.ui.json"), "--name", "from-ui"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "format=ui" in lines(out, "SOURCE")[-1]
    assert saved_graph(project, "from-ui") == saved_graph(project, "from-api")


def test_primitive_reroute_muted_and_bypassed_nodes_convert_as_the_frontend_exports_them(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ui = json.loads((FIXTURES / "txt2img.ui.json").read_text())
    nodes = {n["id"]: n for n in ui["nodes"]}
    # A PrimitiveNode drives the sampler's seed widget.
    ui["nodes"].append(
        {
            "id": 20,
            "type": "PrimitiveNode",
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "INT", "type": "INT", "links": [20], "widget": {"name": "seed"}}],
            "widgets_values": [42, "fixed"],
        }
    )
    nodes[3]["inputs"][4]["link"] = 20
    ui["links"].append([20, 20, 0, 3, 4, "INT"])
    # A bypassed LoRA between the checkpoint and the sampler passes the model through.
    ui["nodes"].append(
        {
            "id": 21,
            "type": "LoraLoader",
            "mode": 4,
            "inputs": [
                {"name": "model", "type": "MODEL", "link": 21},
                {"name": "clip", "type": "CLIP", "link": None},
            ],
            "outputs": [
                {"name": "MODEL", "type": "MODEL", "links": [1]},
                {"name": "CLIP", "type": "CLIP", "links": []},
            ],
            "widgets_values": ["style.safetensors", 1, 1],
        }
    )
    ui["links"] = [link for link in ui["links"] if link[0] != 1]
    ui["links"] += [[1, 21, 0, 3, 0, "MODEL"], [21, 4, 0, 21, 0, "MODEL"]]
    # A muted preview is not sent to ComfyUI.
    ui["nodes"].append(
        {
            "id": 22,
            "type": "PreviewImage",
            "mode": 2,
            "inputs": [{"name": "images", "type": "IMAGE", "link": 22}],
            "outputs": [],
        }
    )
    ui["links"].append([22, 8, 0, 22, 0, "IMAGE"])
    source = tmp_path / "edited.json"
    source.write_text(json.dumps(ui))

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    expected = json.loads((FIXTURES / "txt2img.json").read_text())
    expected["3"]["inputs"]["seed"] = 42  # the PrimitiveNode's value
    assert saved_graph(project, "edited") == expected


def test_node_classes_comfyui_does_not_know_are_reported_before_anything_is_written(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = json.loads((FIXTURES / "txt2img.json").read_text())
    graph["10"] = {"class_type": "FancyUpscaler", "inputs": {"image": ["8", 0]}}
    graph["11"] = {"class_type": "AnotherCustomNode", "inputs": {}}
    source = tmp_path / "custom.json"
    source.write_text(json.dumps(graph))

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR
    assert lines(out, "MISSING_NODE") == [
        "MISSING_NODE AnotherCustomNode workflow=custom",
        "MISSING_NODE FancyUpscaler workflow=custom",
    ]
    assert not (project / "workflows" / "custom").exists()


def test_setting_up_again_keeps_edited_params_and_reports_conflicts(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", str(FIXTURES / "txt2img.json")]) == ExitCode.OK
    mapping_file = project / "workflows" / "txt2img" / "mapping.json"
    data = json.loads(mapping_file.read_text())
    data["params"]["steps"]["max"] = 30
    data["params"]["steps"]["edited"] = True
    data["prompt_guide"] = "describe the scene"
    mapping_file.write_text(json.dumps(data))

    code = main(["setup", str(FIXTURES / "txt2img.ui.json"), "--name", "txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    kept = json.loads(mapping_file.read_text())
    assert kept["params"]["steps"]["max"] == 30
    assert kept["prompt_guide"] == "describe the scene"
    assert manifest(project, "txt2img")["source"]["spec"].endswith("txt2img.ui.json")


def png_with_text(chunks: dict[str, str]) -> bytes:
    """A 1x1 PNG carrying `tEXt` chunks, as ComfyUI's SaveImage writes them."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    text = b"".join(chunk(b"tEXt", k.encode() + b"\0" + v.encode()) for k, v in chunks.items())
    pixels = zlib.compress(b"\x00\xff\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + text
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def webp_with_exif(values: list[str]) -> bytes:
    """A WebP whose EXIF IFD0 holds ASCII entries, as ComfyUI's SaveAnimatedWEBP writes them."""
    entries = [(0x010F - i, v.encode() + b"\0") for i, v in enumerate(values)]
    entries.sort()
    ifd_size = 2 + 12 * len(entries) + 4
    data_offset = 8 + ifd_size
    ifd, blob = struct.pack("<H", len(entries)), b""
    for tag, value in entries:
        ifd += struct.pack("<HHII", tag, 2, len(value), data_offset + len(blob))
        blob += value
    tiff = b"II*\x00" + struct.pack("<I", 8) + ifd + struct.pack("<I", 0) + blob

    def chunk(tag: bytes, data: bytes) -> bytes:
        return tag + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")

    body = b"WEBP" + chunk(b"VP8L", b"\x2f\x00\x00\x00\x00") + chunk(b"EXIF", tiff)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_a_workflow_is_extracted_from_png_metadata(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = (FIXTURES / "txt2img.json").read_text()
    ui = (FIXTURES / "txt2img.ui.json").read_text()
    image = tmp_path / "ComfyUI_00001_.png"
    image.write_bytes(png_with_text({"prompt": api, "workflow": ui}))

    code = main(["setup", str(image), "--name", "from-png"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "container=png" in lines(out, "SOURCE")[0]
    assert saved_graph(project, "from-png") == json.loads(api)


def test_a_workflow_is_extracted_from_webp_metadata(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ui = (FIXTURES / "txt2img.ui.json").read_text()
    image = tmp_path / "ComfyUI_00001_.webp"
    image.write_bytes(webp_with_exif([f"workflow:{ui}"]))

    code = main(["setup", str(image)])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "container=webp format=ui workflow=comfyui_00001_" in lines(out, "SOURCE")[0]
    expected = json.loads((FIXTURES / "txt2img.json").read_text())
    assert saved_graph(project, "comfyui_00001_") == expected


CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
CHECKPOINT_URL = (
    f"https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/resolve/main/{CHECKPOINT}"
)
CHECKPOINT_SHA256 = "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa"


def official_template() -> dict[str, Any]:
    """txt2img as ComfyUI's official templates ship it: model links in node properties."""
    template = json.loads((FIXTURES / "txt2img.ui.json").read_text())
    loader = next(n for n in template["nodes"] if n["type"] == "CheckpointLoaderSimple")
    loader["properties"]["models"] = [
        {
            "name": CHECKPOINT,
            "url": CHECKPOINT_URL,
            "hash": CHECKPOINT_SHA256.upper(),
            "hash_type": "SHA256",
            "directory": "checkpoints",
        }
    ]
    return template


def manifest(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "manifest.json").read_text())


def test_an_official_template_is_read_and_its_model_links_kept_for_the_manifest(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.add_template("default", official_template())

    code = main(["setup", "template:default"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "origin=template" in lines(out, "SOURCE")[0]
    assert lines(out, "MODEL_LINK") == [
        f"MODEL_LINK {CHECKPOINT} dest=checkpoints url={CHECKPOINT_URL} sha256={CHECKPOINT_SHA256}"
    ]
    expected = json.loads((FIXTURES / "txt2img.json").read_text())
    assert saved_graph(project, "default") == expected
    assert manifest(project, "default")["models"] == [
        {
            "filename": CHECKPOINT,
            "dest": "checkpoints",
            "url": CHECKPOINT_URL,
            "sha256": CHECKPOINT_SHA256,
            "binds": ["4.ckpt_name"],
            "size": len(b"weights"),
        }
    ]
    assert manifest(project, "default")["source"] == {"spec": "template:default"}


def test_an_official_template_missing_from_comfyui_is_read_from_the_templates_repo(
    project: Path, fake_internet: FakeInternet, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_internet.github_repo(
        "Comfy-Org",
        "workflow_templates",
        "a" * 40,
        {"templates/default.json": json.dumps(official_template())},
    )

    code = main(["setup", "template:default"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert manifest(project, "default")["models"][0]["url"] == CHECKPOINT_URL
    assert fake_internet.requests_to("/github/Comfy-Org/workflow_templates/")


def test_an_unknown_template_is_a_source_error(
    project: Path, fake_internet: FakeInternet, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:nope"])

    assert code == ExitCode.ERROR
    assert lines(capsys.readouterr().out, "SOURCE_ERROR")


def test_a_github_file_page_url_is_read_from_its_raw_file(
    project: Path, fake_internet: FakeInternet, capsys: pytest.CaptureFixture[str]
) -> None:
    ui = (FIXTURES / "txt2img.ui.json").read_text()
    fake_internet.github_repo("someone", "workflows", "b" * 40, {"sd/Text To Image.json": ui})
    url = f"{fake_internet.url}/github/someone/workflows/blob/main/sd/Text To Image.json"

    code = main(["setup", url])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "origin=url container=json format=ui" in lines(out, "SOURCE")[0]
    expected = json.loads((FIXTURES / "txt2img.json").read_text())
    assert saved_graph(project, "text-to-image") == expected
    assert fake_internet.requests_to("/github/someone/workflows/raw/main/sd/")


def test_a_raw_json_url_and_a_hugging_face_png_page_are_read(
    project: Path, fake_internet: FakeInternet, capsys: pytest.CaptureFixture[str]
) -> None:
    api = (FIXTURES / "txt2img.json").read_text()
    raw = fake_internet.hf_file("someone/flows", "txt2img_api.json", api.encode())
    png = fake_internet.hf_file("someone/flows", "examples/cat.png", png_with_text({"prompt": api}))
    page = f"{fake_internet.url}/hf/someone/flows/blob/main/examples/cat.png"

    assert main(["setup", fake_internet.hf_url(raw)]) == ExitCode.OK
    code = main(["setup", page])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert saved_graph(project, "txt2img_api") == json.loads(api)
    assert "origin=url container=png" in lines(out, "SOURCE")[-1]
    assert saved_graph(project, "cat") == json.loads(api)
    assert fake_internet.cdn_requests[-1].path == f"/cdn/someone/flows/{png.path}"


def test_a_missing_url_is_a_source_error(
    project: Path, fake_internet: FakeInternet, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", f"{fake_internet.url}/hf/someone/flows/resolve/main/gone.json"])

    assert code == ExitCode.ERROR
    assert "HTTP 404" in lines(capsys.readouterr().out, "SOURCE_ERROR")[0]


def test_an_image_without_a_workflow_is_a_source_error(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(png_with_text({"Software": "a camera"}))

    code = main(["setup", str(image)])

    out = capsys.readouterr().out
    assert code == ExitCode.ERROR
    assert lines(out, "SOURCE_ERROR")
    assert not (project / "workflows" / "photo").exists()
