"""The Mapping module through its public interface: generate, resolve/apply, merge, validate."""

import json
from pathlib import Path
from typing import Any

import pytest

from comfy_gateway import mapping
from comfy_gateway.mapping import Mapping

FIXTURES = Path(__file__).parent / "fixtures" / "workflows"
RECORDED = Path(__file__).parent / "fakes" / "recorded" / "object_info.json"


def load_workflow(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


@pytest.fixture
def node_defs() -> dict[str, Any]:
    return json.loads(RECORDED.read_text())


class TestGenerate:
    def test_text_to_image_gives_prompt_size_seed_and_steps(
        self, node_defs: dict[str, Any]
    ) -> None:
        generated = mapping.generate("txt2img", load_workflow("txt2img"), node_defs).to_dict()

        assert generated["id"] == "txt2img"
        assert generated["kind"] == "image"
        params = generated["params"]
        assert params["prompt"] == {
            "type": "string",
            "required": True,
            "default": "a photo of a cat",
            "binds": [{"to": "6.text", "title": "Positive Prompt"}],
        }
        assert params["negative_prompt"] == {
            "type": "string",
            "default": "blurry, watermark",
            "binds": [{"to": "7.text", "title": "Negative Prompt"}],
        }
        assert params["width"] == {
            "type": "int",
            "default": 512,
            "min": 16,
            "max": 16384,
            "multiple_of": 8,
            "binds": [{"to": "5.width", "title": "Empty Latent Image"}],
        }
        assert params["height"]["default"] == 768
        assert params["height"]["binds"] == [{"to": "5.height", "title": "Empty Latent Image"}]
        assert params["seed"] == {
            "type": "int",
            "default": "random",
            "min": 0,
            "max": 18446744073709551615,
            "binds": [{"to": "3.seed", "title": "KSampler"}],
        }
        assert params["steps"] == {
            "type": "int",
            "default": 20,
            "min": 1,
            "max": 10000,
            "binds": [{"to": "3.steps", "title": "KSampler"}],
        }
        assert params["batch_size"]["binds"] == [
            {"to": "5.batch_size", "title": "Empty Latent Image"}
        ]
        assert generated["outputs"] == [{"node": "9", "type": "image", "name": "image"}]
        assert generated["prompt_guide"] == ""

    def test_image_loaders_give_one_required_image_param_each(
        self, node_defs: dict[str, Any]
    ) -> None:
        generated = mapping.generate("edit", load_workflow("edit_two_refs"), node_defs).to_dict()

        assert generated["kind"] == "image_edit"
        params = generated["params"]
        assert params["image_1"] == {
            "type": "image",
            "required": True,
            "binds": [{"to": "10.image", "title": "Reference 1"}],
        }
        assert params["image_2"]["binds"] == [{"to": "11.image", "title": "Reference 2"}]
        assert params["prompt"]["binds"] == [{"to": "20.text", "title": "Prompt"}]
        assert params["negative_prompt"]["binds"] == [{"to": "21.text", "title": "Negative"}]

    def test_generated_mapping_round_trips_through_json(self, node_defs: dict[str, Any]) -> None:
        generated = mapping.generate("txt2img", load_workflow("txt2img"), node_defs)

        again = Mapping.from_dict(json.loads(json.dumps(generated.to_dict())))

        assert again == generated

    def test_test_overrides_ask_for_one_step_at_a_small_size(
        self, node_defs: dict[str, Any]
    ) -> None:
        generated = mapping.generate("txt2img", load_workflow("txt2img"), node_defs)

        assert generated.test_overrides == {"steps": 1, "width": 256, "height": 256}


VIDEO_GRAPH: dict[str, Any] = {
    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "waves", "clip": ["9", 0]}},
    "2": {
        "class_type": "EmptyHunyuanLatentVideo",
        "inputs": {"width": 832, "height": 480, "length": 81, "batch_size": 1},
    },
    "3": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 30, "sampler_name": "euler"}},
    "4": {"class_type": "SaveVideo", "inputs": {"video": ["8", 0]}},
}


def video_mapping(**frames: Any) -> Mapping:
    """The generated video Mapping plus a `duration` Param that drives `frames`."""
    m = mapping.generate("video", VIDEO_GRAPH)
    m.params["duration"] = mapping.Param(type="number", default=5)
    m.params["frames"].from_ = "duration"
    m.params["frames"].transform = frames.get("transform", [{"mul": 16}, {"round_to": "4k+1"}])
    return m


def applied(m: Mapping, graph: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    return mapping.apply(graph, m, mapping.resolve(m, request))


class TestTransforms:
    def test_video_workflow_gives_frames_and_a_video_kind(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)

        assert m.kind == "video"
        assert [b.to for b in m.params["frames"].binds] == ["2.length"]
        assert m.outputs == [mapping.Output("4", "video", "video")]

    def test_mul_then_round_to_4k_plus_1_turns_seconds_into_frames(self) -> None:
        graph = applied(video_mapping(), VIDEO_GRAPH, {"duration": 5})

        assert graph["2"]["inputs"]["length"] == 81  # 5 s x 16 fps = 80 -> 81

    def test_round_to_8k_plus_1_picks_the_nearest_value_of_that_form(self) -> None:
        m = video_mapping(transform=[{"mul": 24}, {"round_to": "8k+1"}])

        assert applied(m, VIDEO_GRAPH, {"duration": 4})["2"]["inputs"]["length"] == 97  # 96
        assert applied(m, VIDEO_GRAPH, {"duration": 2.5})["2"]["inputs"]["length"] == 57  # 60

    def test_the_source_default_drives_a_derived_param_when_nothing_is_given(self) -> None:
        m = video_mapping()
        m.params["duration"].default = 3

        assert applied(m, VIDEO_GRAPH, {})["2"]["inputs"]["length"] == 49  # 48 -> 49

    def test_a_value_given_for_the_derived_param_itself_wins(self) -> None:
        graph = applied(video_mapping(), VIDEO_GRAPH, {"duration": 5, "frames": 17})

        assert graph["2"]["inputs"]["length"] == 17

    def test_clamp_limits_the_value_to_its_bounds(self) -> None:
        m = video_mapping(transform=[{"mul": 16}, {"clamp": [17, 49]}])

        assert applied(m, VIDEO_GRAPH, {"duration": 10})["2"]["inputs"]["length"] == 49
        assert applied(m, VIDEO_GRAPH, {"duration": 0.5})["2"]["inputs"]["length"] == 17

    def test_from_size_splits_a_size_string_into_width_and_height(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)
        m.params["size"] = mapping.Param(type="string")
        for name in ("width", "height"):
            m.params[name].from_ = "size"
            m.params[name].transform = [{"from_size": name}]

        graph = applied(m, VIDEO_GRAPH, {"size": "1280x720"})

        assert (graph["2"]["inputs"]["width"], graph["2"]["inputs"]["height"]) == (1280, 720)

    def test_from_size_rejects_a_string_that_is_not_w_x_h(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)
        m.params["size"] = mapping.Param(type="string")
        m.params["width"].from_ = "size"
        m.params["width"].transform = [{"from_size": "width"}]

        with pytest.raises(mapping.MappingError, match="size"):
            mapping.resolve(m, {"size": "large"})

    def test_enum_map_translates_client_words_into_workflow_values(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)
        m.params["quality"] = mapping.Param(type="string", default="fast", enum=["fast", "best"])
        m.params["sampler"] = mapping.Param(
            type="string",
            binds=[mapping.Bind("3", "sampler_name")],
            from_="quality",
            transform=[{"enum_map": {"fast": "euler", "best": "dpmpp_2m"}}],
        )

        best = applied(m, VIDEO_GRAPH, {"quality": "best"})
        assert best["3"]["inputs"]["sampler_name"] == "dpmpp_2m"
        assert applied(m, VIDEO_GRAPH, {})["3"]["inputs"]["sampler_name"] == "euler"

    def test_an_unknown_transform_is_refused(self) -> None:
        m = video_mapping(transform=[{"eval": "1+1"}])

        with pytest.raises(mapping.MappingError, match="eval"):
            mapping.resolve(m, {"duration": 1})


class TestMerge:
    def test_edited_params_survive_and_the_rest_are_regenerated(
        self, node_defs: dict[str, Any]
    ) -> None:
        graph = load_workflow("txt2img")
        existing = mapping.generate("txt2img", graph, node_defs)
        existing.params["steps"].max = 50
        existing.params["steps"].edited = True
        existing.params["width"].max = 4096  # not marked edited: regeneration replaces it
        graph["6"]["inputs"]["text"] = "a photo of a dog"
        graph["3"]["inputs"]["steps"] = 30

        merged = mapping.merge(existing, mapping.generate("txt2img", graph, node_defs), graph)

        assert merged.mapping.params["steps"].max == 50
        assert merged.mapping.params["steps"].default == 20
        assert merged.mapping.params["width"].max == 16384
        assert merged.mapping.params["prompt"].default == "a photo of a dog"
        assert merged.conflicts == []

    def test_user_added_params_prompt_guide_and_test_overrides_are_kept(
        self, node_defs: dict[str, Any]
    ) -> None:
        graph = load_workflow("txt2img")
        existing = mapping.generate("txt2img", graph, node_defs)
        existing.params["cfg"] = mapping.Param(
            type="number", default=7, binds=[mapping.Bind("3", "cfg", "KSampler")], edited=True
        )
        existing.prompt_guide = "Describe one subject."
        existing.test_overrides["steps"] = 2

        merged = mapping.merge(existing, mapping.generate("txt2img", graph, node_defs), graph)

        assert merged.mapping.params["cfg"].default == 7
        assert merged.mapping.prompt_guide == "Describe one subject."
        assert merged.mapping.test_overrides == {"steps": 2, "width": 256, "height": 256}

    def test_binds_whose_node_vanished_are_reported(self, node_defs: dict[str, Any]) -> None:
        graph = load_workflow("txt2img")
        existing = mapping.generate("txt2img", graph, node_defs)
        existing.params["cfg"] = mapping.Param(
            type="number", binds=[mapping.Bind("12", "cfg", "Old Sampler")], edited=True
        )

        merged = mapping.merge(existing, mapping.generate("txt2img", graph, node_defs), graph)

        assert merged.mapping.params["cfg"].binds == [mapping.Bind("12", "cfg", "Old Sampler")]
        assert [(c.code, c.param, c.bind) for c in merged.conflicts] == [
            ("MISSING_NODE", "cfg", "12.cfg")
        ]

    def test_binds_whose_node_was_renamed_are_reported(self, node_defs: dict[str, Any]) -> None:
        graph = load_workflow("txt2img")
        existing = mapping.generate("txt2img", graph, node_defs)
        existing.params["prompt"].edited = True
        graph["6"]["_meta"]["title"] = "Style Prompt"

        merged = mapping.merge(existing, mapping.generate("txt2img", graph, node_defs), graph)

        assert [(c.code, c.param, c.bind) for c in merged.conflicts] == [
            ("TITLE_CHANGED", "prompt", "6.text")
        ]


def _bind_to_missing_node(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["steps"].binds.append(mapping.Bind("99", "steps", "Gone"))


def _bind_to_missing_field(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["steps"].binds.append(mapping.Bind("3", "colour", "KSampler"))


def _default_below_minimum(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["steps"].default = 0


def _default_not_a_multiple(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["width"].default = 513


def _max_above_comfyui_max(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["width"].max = 20000


def _bad_combo_default(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["sampler"] = mapping.Param(
        type="string", default="warp", binds=[mapping.Bind("3", "sampler_name", "KSampler")]
    )


def _bad_combo_in_enum_map(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["quality"] = mapping.Param(type="string", default="fast")
    m.params["sampler"] = mapping.Param(
        type="string",
        binds=[mapping.Bind("3", "sampler_name", "KSampler")],
        from_="quality",
        transform=[{"enum_map": {"fast": "euler", "best": "warp"}}],
    )


def _output_node_missing(m: Mapping, graph: dict[str, Any]) -> None:
    m.outputs = [mapping.Output("99", "image", "image")]


def _output_node_saves_nothing(m: Mapping, graph: dict[str, Any]) -> None:
    m.outputs = [mapping.Output("8", "image", "image")]


def _no_outputs(m: Mapping, graph: dict[str, Any]) -> None:
    m.outputs = []


def _node_retitled(m: Mapping, graph: dict[str, Any]) -> None:
    graph["5"]["_meta"]["title"] = "Canvas"


def _unknown_node_class(m: Mapping, graph: dict[str, Any]) -> None:
    graph["4"]["class_type"] = "SomeCustomLoader"


def _wrong_type(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["prompt"].type = "int"


def _bad_transform(m: Mapping, graph: dict[str, Any]) -> None:
    m.params["width"].from_ = "size"


def _unknown_test_override(m: Mapping, graph: dict[str, Any]) -> None:
    m.test_overrides["colour"] = "red"


class TestValidate:
    @pytest.mark.parametrize("fixture", ["txt2img", "edit_two_refs"])
    def test_a_generated_mapping_is_valid(self, node_defs: dict[str, Any], fixture: str) -> None:
        graph = load_workflow(fixture)

        assert mapping.validate(graph, mapping.generate("t", graph, node_defs), node_defs) == []

    def test_an_optional_image_whose_pruning_removes_another_params_node_is_reported(
        self, node_defs: dict[str, Any]
    ) -> None:
        # image_1's loader feeds the VAEEncode's required `pixels`: leaving it out prunes
        # the KSampler too, the node `seed` and `steps` write to.
        graph = load_workflow("edit_two_refs")
        m = mapping.generate("edit", graph, node_defs)
        m.params["image_1"].required = False

        problems = mapping.validate(graph, m, node_defs)

        (pruned,) = [p for p in problems if p.code == "PRUNES_BIND"]
        assert pruned.param == "image_1"
        assert "seed" in pruned.detail and "steps" in pruned.detail
        assert "node 30" in pruned.detail

    @pytest.mark.parametrize(
        ("breakage", "code", "param"),
        [
            (_bind_to_missing_node, "MISSING_NODE", "steps"),
            (_bind_to_missing_field, "MISSING_FIELD", "steps"),
            (_default_below_minimum, "OUT_OF_RANGE", "steps"),
            (_default_not_a_multiple, "OUT_OF_RANGE", "width"),
            (_max_above_comfyui_max, "OUT_OF_RANGE", "width"),
            (_bad_combo_default, "BAD_ENUM", "sampler"),
            (_bad_combo_in_enum_map, "BAD_ENUM", "sampler"),
            (_output_node_missing, "MISSING_OUTPUT", None),
            (_output_node_saves_nothing, "MISSING_OUTPUT", None),
            (_no_outputs, "MISSING_OUTPUT", None),
            (_node_retitled, "TITLE_CHANGED", "width"),
            (_unknown_node_class, "UNKNOWN_NODE_CLASS", None),
            (_wrong_type, "TYPE_MISMATCH", "prompt"),
            (_bad_transform, "BAD_TRANSFORM", "width"),
            (_unknown_test_override, "UNKNOWN_PARAM", None),
        ],
    )
    def test_each_kind_of_mistake_is_caught(
        self, node_defs: dict[str, Any], breakage: Any, code: str, param: str | None
    ) -> None:
        graph = load_workflow("txt2img")
        m = mapping.generate("t", graph, node_defs)
        breakage(m, graph)

        problems = mapping.validate(graph, m, node_defs)

        assert (code, param) in [(p.code, p.param) for p in problems]


class TestResolve:
    def test_random_seed_is_resolved_and_returned(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)

        values = mapping.resolve(m, {})

        assert isinstance(values["seed"], int)
        assert mapping.apply(VIDEO_GRAPH, m, values)["3"]["inputs"]["seed"] == values["seed"]

    def test_apply_leaves_the_original_graph_untouched(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)

        mapping.apply(VIDEO_GRAPH, m, mapping.resolve(m, {"prompt": "rain"}))

        assert VIDEO_GRAPH["1"]["inputs"]["text"] == "waves"

    @pytest.mark.parametrize(
        ("request_", "message"),
        [
            ({"colour": "red"}, "unknown param colour"),
            ({"steps": 0}, "steps"),
            ({"steps": "many"}, "steps"),
            ({"width": 833}, "multiple of 8"),
        ],
    )
    def test_bad_requests_are_refused(self, request_: dict[str, Any], message: str) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)
        m.params["steps"].min = 1
        m.params["width"].multiple_of = 8

        with pytest.raises(mapping.MappingError, match=message):
            mapping.resolve(m, request_)

    def test_a_missing_required_param_is_refused(self, node_defs: dict[str, Any]) -> None:
        m = mapping.generate("edit", load_workflow("edit_two_refs"), node_defs)

        with pytest.raises(mapping.MappingError, match="image_1 is required"):
            mapping.resolve(m, {"image_2": "b.png"})

    def test_pruning_an_unset_optional_image_needs_the_node_definitions(
        self, node_defs: dict[str, Any]
    ) -> None:
        graph = load_workflow("edit_two_refs")
        m = mapping.generate("edit", graph, node_defs)
        m.params["image_2"].required = False
        values = mapping.resolve(m, {"image_1": "a.png"})

        with pytest.raises(mapping.MappingError, match="node definitions"):
            mapping.apply(graph, m, values)
        assert "11" not in mapping.apply(graph, m, values, node_defs)

    def test_a_value_outside_the_enum_is_refused(self) -> None:
        m = mapping.generate("video", VIDEO_GRAPH)
        m.params["quality"] = mapping.Param(type="string", enum=["fast", "best"])

        with pytest.raises(mapping.MappingError, match="quality"):
            mapping.resolve(m, {"quality": "ultra"})
