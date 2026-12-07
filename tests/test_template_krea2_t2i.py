"""The `krea2-t2i` Predefined Template: Krea 2 Turbo text to image."""

from pathlib import Path
from typing import Any

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from fakes.plugin import FakeComfy
from template_helpers import fields, install_models, lines, mapping_of, submitted


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    install_models(fake_comfy, "krea2-t2i")
    return project_dir


def inputs_by_class(prompt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {node["class_type"]: node["inputs"] for node in prompt.values()}


def test_krea2_t2i_description_names_the_krea_2_community_license(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["templates", "--all"]) == ExitCode.OK
    rows = [line for line in capsys.readouterr().out.splitlines() if "krea2-t2i" in line]

    assert rows
    assert "Krea 2 Community License" in fields(rows[0])["description"]


def test_krea2_t2i_quick_test_run_sends_its_overrides_to_the_graph(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:krea2-t2i", "--test", "quick"])

    assert code == ExitCode.OK, capsys.readouterr().out
    overrides = mapping_of(project, "krea2-t2i")["test"]["overrides"]
    first, second = (inputs_by_class(p) for p in submitted(fake_comfy)[:2])
    assert first["CLIPTextEncode"]["text"] == overrides["prompt"]
    assert first["KSampler"]["steps"] == overrides["steps"]
    assert (first["EmptyLatentImage"]["width"], first["EmptyLatentImage"]["height"]) == (1024, 1024)
    assert first["KSampler"]["seed"] != second["KSampler"]["seed"]
    assert first["CLIPLoader"]["type"] == "krea2"


def test_krea2_t2i_standard_test_run_uses_8_steps_at_1024(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:krea2-t2i"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "READY")
    first = inputs_by_class(submitted(fake_comfy)[0])
    assert first["KSampler"]["steps"] == 8
    assert (first["EmptyLatentImage"]["width"], first["EmptyLatentImage"]["height"]) == (1024, 1024)


def test_krea2_t2i_prompt_guide_carries_krea_prompting_tips(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:krea2-t2i", "--test", "skip"])

    assert code == ExitCode.OK, capsys.readouterr().out

    guide = mapping_of(project, "krea2-t2i")["prompt_guide"]
    assert "paragraph" in guide
    assert "negative prompt" in guide
    assert "quotes" in guide
