"""The real-GPU suite: every Predefined Template sets up and passes its Test run on a real ComfyUI.

Opt-in only (`uv run pytest -m gpu`); never part of CI. It downloads tens of GB of models
into the real ComfyUI's model folders (with SHA-256 checks) and runs them on the GPU.

- ComfyUI must be running and reachable at `CG_GPU_COMFY_URL` (default
  http://127.0.0.1:8188); `cg doctor` discovers its root, Python and launcher.
- `ltx-t2v` downloads from a gated Hugging Face repo: accept the licence at
  https://huggingface.co/Lightricks/LTX-2.5 and export `HF_TOKEN`; the test copies it
  into the throwaway Project's `.env` (the gateway reads secrets only from there).
- `CG_GPU_TEMPLATES` (comma-separated) limits the run to some Templates.
- The Project folder is kept under pytest's basetemp so the Test runs can be inspected.
- Each Template also runs at the `standard` level (its Task's reference job), which
  records the time `cg templates` shows for it on this machine.
"""

import os
import sys
from pathlib import Path

import pytest

from comfy_gateway.cli import main
from comfy_gateway.output import ExitCode
from comfy_gateway.templates import predefined

TEMPLATES = [t.name for t in predefined()]
SELECTED = [
    name
    for name in TEMPLATES
    if not os.environ.get("CG_GPU_TEMPLATES") or name in os.environ["CG_GPU_TEMPLATES"].split(",")
]
JOB_TIMEOUT = "1800"


@pytest.fixture(scope="module")
def real_project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    project = tmp_path_factory.mktemp("gpu-project")
    (project / "workflows").mkdir()
    url = os.environ.get("CG_GPU_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
    port = url.rsplit(":", 1)[-1]
    env = {"CG_DATA_DIR": "data", "COMFY_URL": url, "CG_COMFY_PORTS": port}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    (project / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    return project


@pytest.fixture
def in_project(real_project: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CG_PROJECT_DIR", str(real_project))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return real_project


@pytest.mark.gpu
def test_cg_doctor_finds_the_real_comfyui(
    in_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["doctor"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert any(line.startswith("COMFY up") for line in out.splitlines()), out


@pytest.mark.gpu
@pytest.mark.parametrize("template", SELECTED)
def test_template_sets_up_and_passes_its_test_run_on_the_real_comfyui(
    template: str, in_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["setup", f"template:{template}", "--yes", "--timeout", JOB_TIMEOUT])

    out = capsys.readouterr().out
    if code == ExitCode.MISSING_SECRET:
        pytest.fail(f"{template} needs HF_TOKEN (see this module's docstring):\n{out}")
    assert code == ExitCode.OK, out
    assert out.splitlines()[-1].startswith(f"READY {template}"), out

    # A second, standalone Test run of the Workflow folder setup wrote.
    code = main(["test", template, "--timeout", JOB_TIMEOUT])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert any(line.startswith(f"PASS {template}") for line in out.splitlines()), out


@pytest.mark.gpu
@pytest.mark.parametrize("template", SELECTED)
def test_template_standard_run_records_its_time_on_the_real_comfyui(
    template: str, in_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A standard-level Test run (the Task's reference job) gives the inventory a time.

    Runs after the setup test above, which installed the Template in the shared Project.
    """
    code = main(["test", template, "--level", "standard", "--timeout", JOB_TIMEOUT])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert any(line.startswith(f"PASS {template} level=standard") for line in out.splitlines())

    assert main(["templates", "--all"]) == ExitCode.OK
    out = capsys.readouterr().out
    (row,) = [line for line in out.splitlines() if line.startswith(f"TEMPLATE {template} ")]
    time = row.split(" time=", 1)[1].split()[0]
    assert time != "not_measured", row
    print(f"{template} standard run: {time} s", file=sys.stderr)
