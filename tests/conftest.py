import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `gpu` tests unless the `-m` expression names the `gpu` marker."""
    if "gpu" in config.option.markexpr:
        return
    skip_gpu = pytest.mark.skip(reason="needs a real ComfyUI and GPU; run with: pytest -m gpu")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip_gpu)
