from pathlib import Path

import pytest

from fakes.plugin import FakeComfy


@pytest.fixture
def project(project_dir: Path, fake_comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Project folder `cg` runs in, talking to the fake ComfyUI.

    A test module that needs more (models installed, ...) overrides it, taking this one
    as its `project` argument.
    """
    monkeypatch.setenv("CG_PROJECT_DIR", str(project_dir))
    monkeypatch.delenv("COMFY_URL", raising=False)
    return project_dir


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `gpu` tests unless the `-m` expression names the `gpu` marker."""
    if "gpu" in config.option.markexpr:
        return
    skip_gpu = pytest.mark.skip(reason="needs a real ComfyUI and GPU; run with: pytest -m gpu")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip_gpu)
