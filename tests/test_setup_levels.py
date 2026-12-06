"""`cg setup --test skip|quick|standard|full`: the Test level of every Source set up."""

import io
import json
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.config import Config
from comfy_gateway.output import ExitCode
from comfy_gateway.server import Gateway
from fakes.plugin import FakeComfy
from template_helpers import install_models
from test_server import BASE, fetch, sdk
from test_test_levels import inputs_sent

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"


class NoTerminal(io.StringIO):
    def isatty(self) -> bool:
        return False


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.setattr("sys.stdin", NoTerminal(""))
    fake_comfy.add_model("checkpoints", CHECKPOINT)
    install_models(fake_comfy, "z-image-turbo")
    return project_dir


def lines(out: str, code: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{code} ")]


def test_a_custom_workflow_is_tested_at_quick_by_default(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", str(FIXTURES / "txt2img.json")])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    # The txt2img fixture is 512x768: quick keeps its shape at about 1K.
    assert inputs_sent(fake_comfy, "width", "height") == [(680, 1024), (680, 1024)]
    assert lines(out, "PASS")[0].startswith("PASS txt2img level=quick dir=")
    assert out.splitlines()[-1].startswith("READY txt2img dir=")


def test_a_predefined_template_is_tested_at_standard_by_default(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", "template:z-image-turbo"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert inputs_sent(fake_comfy, "width", "height") == [(1024, 1024), (1024, 1024)]
    assert lines(out, "PASS")[0].startswith("PASS z-image-turbo level=standard dir=")
    assert out.splitlines()[-1].startswith("READY z-image-turbo dir=")


def test_a_comfyui_official_template_is_a_custom_workflow_tested_at_quick_by_default(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_comfy.add_template("official-txt2img", json.loads((FIXTURES / "txt2img.json").read_text()))

    code = main(["setup", "template:official-txt2img"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert lines(out, "PASS")[0].startswith("PASS official-txt2img level=quick dir=")


def test_an_explicit_level_applies_to_every_source(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["setup", "template:z-image-turbo", str(FIXTURES / "txt2img.json"), "--test", "full"]
    )

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    # Both: standard's two seeds at 1024x1024, then the large run at 2048x2048.
    each = [(1024, 1024), (1024, 1024), (2048, 2048)]
    assert inputs_sent(fake_comfy, "width", "height") == each + each
    assert [line.split(" dir=")[0] for line in lines(out, "PASS")] == [
        "PASS z-image-turbo level=full",
        "PASS txt2img level=full",
    ]


async def test_skip_installs_untested_succeeds_and_the_workflow_is_served_as_untested(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["setup", "template:z-image-turbo", str(FIXTURES / "txt2img.json"), "--test", "skip"]
    )

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert not inputs_sent(fake_comfy, "width", "height")
    assert lines(out, "INSTALLED_UNTESTED") == [
        "INSTALLED_UNTESTED z-image-turbo source=template:z-image-turbo",
        f"INSTALLED_UNTESTED txt2img source={FIXTURES / 'txt2img.json'}",
    ]
    assert not lines(out, "READY")

    gateway = Gateway(Config.load(project))
    gateway.start()
    try:
        assert gateway.wait_ready(30)
        async with sdk(gateway) as client:
            listed = (await fetch(client, f"{BASE}/v1/models")).json()["data"]
    finally:
        gateway.close()
    assert {m["id"]: m["untested"] for m in listed} == {"z-image-turbo": True, "txt2img": True}
