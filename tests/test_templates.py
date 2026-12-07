"""Every Predefined Template: listed by `cg templates`, set up by `cg setup template:<name>`.

The expectations per Template are in `tests/curated/<name>.py`; a Template's own
tests are in `tests/test_template_<name>.py`.
"""

import json
import re
from pathlib import Path

import pytest

from comfy_gateway import templates
from comfy_gateway.cli import main
from comfy_gateway.mapping.schema import TASKS
from comfy_gateway.output import ExitCode
from curated import CURATED
from fakes.plugin import FakeComfy, FakeNvidiaSmi
from template_helpers import fields, install_models, lines, mapping_of, submitted


@pytest.fixture
def no_gpu(fake_nvidia_smi: FakeNvidiaSmi) -> None:
    """No GPU detected: the inventory hides nothing for VRAM."""
    fake_nvidia_smi.set_gpus()


def predefined(out: str) -> dict[str, dict[str, str]]:
    """The `TEMPLATE` rows of the predefined section, by name."""
    rows = {line.split()[1]: fields(line) for line in lines(out, "TEMPLATE")}
    return {name: row for name, row in rows.items() if row["section"] == "predefined"}


def test_every_shipped_template_has_its_expectations_in_tests_curated() -> None:
    assert {t.name for t in templates.predefined()} == set(CURATED)


def test_cg_templates_lists_each_predefined_template_with_its_kind_task_label_and_pick_if(
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    listed = predefined(out)
    assert set(listed) == set(CURATED)
    for name, curated in CURATED.items():
        row = listed[name]
        assert row["kind"] == curated.kind
        assert row["source"] == f"template:{name}"
        assert row["tasks"] == curated.task
        assert row["label"] == curated.label
        assert row["pick_if"].strip()
        assert row["version"].strip()


@pytest.mark.parametrize(
    ("task", "labels"),
    [
        ("text2image", {"fast", "balanced", "best_quality"}),
        ("image2image", {"fast", "balanced", "best_quality"}),
        # The spec: LTX-2.5 is the fast one, H3 the best quality; nothing in between.
        ("text2video", {"fast", "best_quality"}),
        ("image2video", {"fast", "balanced", "best_quality"}),
        ("text2audio", {"fast", "balanced", "best_quality"}),
    ],
)
def test_cg_templates_task_rows_span_fast_to_best_quality_with_distinct_pick_ifs(
    task: str,
    labels: set[str],
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates", "--task", task])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    rows = predefined(out).values()
    assert {row["label"] for row in rows} == labels
    pick_ifs = [row["pick_if"] for row in rows]
    assert len(set(pick_ifs)) == len(pick_ifs)


@pytest.mark.parametrize("task", TASKS)
def test_cg_templates_task_lists_only_the_templates_serving_that_task(
    task: str,
    no_gpu: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["templates", "--task", task])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert set(predefined(out)) == {name for name, c in CURATED.items() if c.task == task}


def test_cg_templates_unknown_task_is_an_error(
    no_gpu: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["templates", "--task", "text2banana"])

    assert exit_info.value.code == ExitCode.USAGE
    assert lines(capsys.readouterr().out, "TEMPLATE") == []


@pytest.mark.parametrize("template", sorted(CURATED))
def test_each_template_sets_up_and_passes_its_test_run(
    template: str, project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, template)

    code = main(["setup", f"template:{template}"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    assert "origin=template" in lines(out, "SOURCE")[0]
    assert lines(out, "PASS"), out
    assert out.splitlines()[-1].startswith(f"READY {template}")
    mapping = mapping_of(project, template)
    assert mapping["id"] == template
    assert mapping["kind"] == CURATED[template].kind
    assert mapping["prompt_guide"]
    assert "prompt" in mapping["params"]
    assert mapping["test"]["overrides"]
    # The Test run drove the workflow with the Template's test prompt.
    prompts = submitted(fake_comfy)
    assert len(prompts) >= 2
    texts = json.dumps(prompts[0])
    assert json.dumps(mapping["test"]["overrides"]["prompt"])[1:-1] in texts


@pytest.mark.parametrize("template", sorted(CURATED))
def test_each_templates_models_come_from_the_catalog_with_pinned_url_size_and_sha256(
    template: str, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Nothing installed, and no Hugging Face reachable: the Catalog alone must place every model.
    code = main(["setup", f"template:{template}"])

    out = capsys.readouterr().out
    assert code == ExitCode.NEEDS_CONFIRMATION, out
    assert not lines(out, "UNRESOLVED") and not lines(out, "CANDIDATE"), out
    missing = {line.split()[1]: fields(line) for line in lines(out, "MISSING_MODEL")}
    assert set(missing) == {filename for _, filename in CURATED[template].models}
    for folder, filename in CURATED[template].models:
        model = missing[filename]
        assert model["dest"] == folder  # a dest with spaces is JSON-quoted on the line
        assert "/resolve/" in model["url"] and model["size"]
        assert re.fullmatch(r"[0-9a-f]{64}", model["sha256"]), model


def test_a_template_set_up_under_another_name_keeps_the_users_mapping_edits_on_rerun(
    project: Path, fake_comfy: FakeComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    install_models(fake_comfy, "z-image-turbo")
    assert main(["setup", "template:z-image-turbo", "--name", "portraits"]) == ExitCode.OK
    path = project / "workflows" / "portraits" / "mapping.json"
    mapping = json.loads(path.read_text("utf-8"))
    assert mapping["id"] == "portraits"
    mapping["prompt_guide"] = "Only head-and-shoulders portraits."
    mapping["params"]["steps"]["default"] = 6
    mapping["params"]["steps"]["edited"] = True
    path.write_text(json.dumps(mapping), "utf-8")

    code = main(["setup", "template:z-image-turbo", "--name", "portraits"])

    out = capsys.readouterr().out
    assert code == ExitCode.OK, out
    kept = mapping_of(project, "portraits")
    assert kept["prompt_guide"] == "Only head-and-shoulders portraits."
    assert kept["params"]["steps"]["default"] == 6
    assert kept["params"]["prompt"]["required"] is True
