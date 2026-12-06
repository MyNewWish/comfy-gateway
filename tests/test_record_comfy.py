"""`tests/fakes/record_comfy.py --add CLASS...`: record new node classes without touching
the rest of the fake ComfyUI's recorded responses."""

import json
import shutil
from pathlib import Path

from fakes import record_comfy
from fakes.plugin import FakeComfy


def test_add_records_only_the_named_classes_and_leaves_everything_else_alone(
    tmp_path: Path, fake_comfy: FakeComfy
) -> None:
    recorded = tmp_path / "recorded"
    shutil.copytree(record_comfy.RECORDED, recorded)
    info_file = recorded / "object_info.json"
    info = json.loads(info_file.read_text("utf-8"))
    removed = info.pop("SaveImage")
    info["KSampler"]["description"] = "kept as recorded"
    # A hand-compacted layout, as the recorded file has.
    text = json.dumps(info, indent=1, separators=(",", ": ")) + "\n"
    info_file.write_text(text, "utf-8", newline="\n")
    before = {p.name: p.read_bytes() for p in recorded.iterdir() if p.name != info_file.name}

    record_comfy.main([fake_comfy.url, "--add", "SaveImage", "--recorded", str(recorded)])

    after = json.loads(info_file.read_text("utf-8"))
    assert after["SaveImage"] == removed
    assert list(after) == [*info, "SaveImage"]  # existing order kept, new class appended
    assert after["KSampler"]["description"] == "kept as recorded"
    # Classes already recorded keep their text, so the diff is only the added class.
    assert info_file.read_text("utf-8").startswith(text.rstrip().removesuffix("}").rstrip())
    assert {p.name: p.read_bytes() for p in recorded.iterdir() if p.name != info_file.name} == (
        before
    )


def test_add_empties_the_options_of_loader_fields(tmp_path: Path, fake_comfy: FakeComfy) -> None:
    fake_comfy.add_model("checkpoints", "x.safetensors")
    recorded = tmp_path / "recorded"
    shutil.copytree(record_comfy.RECORDED, recorded)
    info_file = recorded / "object_info.json"
    info = json.loads(info_file.read_text("utf-8"))
    del info["CheckpointLoaderSimple"]
    info_file.write_text(json.dumps(info, indent=2) + "\n", "utf-8")

    record_comfy.main(
        [fake_comfy.url, "--add", "CheckpointLoaderSimple", "--recorded", str(recorded)]
    )

    after = json.loads(info_file.read_text("utf-8"))
    assert after["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] == []
