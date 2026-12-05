import pytest

GPU_AND_PLAIN_TESTS = """
import pytest

@pytest.mark.gpu
def test_needs_gpu():
    pass

def test_plain():
    pass
"""


@pytest.fixture
def project(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.copy_example("tests/conftest.py")
    pytester.makeini(
        "[pytest]\n"
        "asyncio_default_fixture_loop_scope = function\n"
        "markers =\n"
        "    gpu: real ComfyUI and GPU\n"
    )
    pytester.makepyfile(GPU_AND_PLAIN_TESTS)
    return pytester


def test_gpu_tests_are_skipped_by_default(project: pytest.Pytester) -> None:
    project.runpytest().assert_outcomes(passed=1, skipped=1)


def test_gpu_tests_run_when_selected_with_marker(project: pytest.Pytester) -> None:
    project.runpytest("-m", "gpu").assert_outcomes(passed=1, deselected=1)


def test_other_marker_selections_still_skip_gpu_tests(project: pytest.Pytester) -> None:
    project.runpytest("-m", "gpu or not gpu").assert_outcomes(passed=2)
    project.runpytest("-k", "needs_gpu").assert_outcomes(skipped=1, deselected=1)
