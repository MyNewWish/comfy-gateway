"""Custom Workflows: their Task is guessed at `cg setup` and they are listed by `cg templates`."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"

Graph = dict[str, Any]


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    # The checkpoints the fixture graphs load are already installed.
    for name in (
        "v1-5-pruned-emaonly.safetensors",
        "video_model.safetensors",
        "ace_step_v1_3.5b.safetensors",
    ):
        fake_comfy.add_model("checkpoints", name)
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def fields(line: str) -> dict[str, str]:
    """The `key=value` fields of an item line, JSON-quoted values unquoted."""
    pairs = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)', line)
    return {key: json.loads(value) if value.startswith('"') else value for key, value in pairs}


def fixture(name: str) -> Graph:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def text2image() -> Graph:
    return fixture("txt2img")


def image2image() -> Graph:
    return fixture("edit_two_refs")


def text2video() -> Graph:
    return fixture("video")


def image2video() -> Graph:
    graph = fixture("video")
    # The start frame is encoded and sampled from.
    graph["9"] = {"class_type": "LoadImage", "inputs": {"image": "start.png"}}
    graph["10"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["1", 2]}}
    return graph


def text2audio() -> Graph:
    return fixture("music")


def reference2audio() -> Graph:
    graph = fixture("music")
    graph["7"] = {"class_type": "LoadAudio", "inputs": {"audio": "reference.flac"}}
    return graph


GUESSES: dict[str, Callable[[], Graph]] = {
    "text2image": text2image,
    "image2image": image2image,
    "text2video": text2video,
    "image2video": image2video,
    "text2audio": text2audio,
    "reference2audio": reference2audio,
}


def write_graph(tmp_path: Path, name: str, graph: Graph) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(graph))
    return path


def mapping_of(project: Path, workflow: str) -> dict[str, Any]:
    return json.loads((project / "workflows" / workflow / "mapping.json").read_text("utf-8"))


@pytest.mark.parametrize("task", sorted(GUESSES))
def test_setup_guesses_a_custom_workflows_task_from_its_inputs_and_outputs(
    task: str, project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_graph(tmp_path, f"my-{task}", GUESSES[task]())

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert mapping_of(project, f"my-{task}")["tasks"] == [task]


def test_a_hand_corrected_task_survives_rerunning_setup(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_graph(tmp_path, "edit", image2image())
    assert main(["setup", str(source)]) == ExitCode.OK, capsys.readouterr().out
    path = project / "workflows" / "edit" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    mapping["tasks"] = ["image2image", "text2image"]
    path.write_text(json.dumps(mapping), "utf-8")

    code = main(["setup", str(source)])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert mapping_of(project, "edit")["tasks"] == ["image2image", "text2image"]


def custom_rows(out: str) -> dict[str, dict[str, str]]:
    rows = [line for line in lines(out, "TEMPLATE") if fields(line)["section"] == "custom"]
    return {line.split()[1]: fields(line) for line in rows}


BRING_YOUR_OWN = "bring-your-own"


def test_cg_templates_lists_installed_custom_workflows_with_their_task_and_no_label(
    project: Path, tmp_path: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    for task in ("text2image", "text2video"):
        source = write_graph(tmp_path, f"my-{task}", GUESSES[task]())
        assert main(["setup", str(source)]) == ExitCode.OK, capsys.readouterr().out
    capsys.readouterr()
    fake_comfy.stop()

    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    rows = custom_rows(out)
    assert set(rows) == {"my-text2image", "my-text2video", BRING_YOUR_OWN}
    assert rows["my-text2image"]["tasks"] == "text2image"
    assert rows["my-text2video"]["tasks"] == "text2video"
    assert rows["my-text2video"]["source"] == str(tmp_path / "my-text2video.json")
    for row in rows.values():
        assert "label" not in row


def test_cg_templates_task_filters_the_custom_section_but_keeps_bring_your_own(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for task in ("text2image", "text2video"):
        source = write_graph(tmp_path, f"my-{task}", GUESSES[task]())
        assert main(["setup", str(source)]) == ExitCode.OK, capsys.readouterr().out
    capsys.readouterr()

    code = main(["templates", "--task", "text2video"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    rows = custom_rows(out)
    assert set(rows) == {"my-text2video", BRING_YOUR_OWN}
    assert rows[BRING_YOUR_OWN]["source"] == "<file-or-url>"


def test_a_predefined_template_is_not_listed_in_the_custom_section(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    for folder, filename in [
        ("diffusion_models", "flux-2-klein-4b.safetensors"),
        ("text_encoders", "qwen_3_4b.safetensors"),
        ("vae", "flux2-vae.safetensors"),
    ]:
        fake_comfy.add_model(folder, filename)
    code = main(["setup", "template:flux2-klein-txt2img", "--name", "quick-pics"])
    assert code == ExitCode.OK, capsys.readouterr().out
    capsys.readouterr()

    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert set(custom_rows(out)) == {BRING_YOUR_OWN}


def test_cg_templates_outside_a_project_still_offers_bring_your_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CG_PROJECT_DIR", raising=False)

    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert set(custom_rows(out)) == {BRING_YOUR_OWN}
