# 6. Optional media Params prune their loaders

Status: accepted (2026-12-06)

## Context
Edit and reference models take a variable number of pictures (up to 3, 9 or 16). A Mapping writes values into a fixed graph, so a reference the client leaves out would keep the graph's placeholder file name and fail in ComfyUI. Making every reference required forces clients to send the maximum.

## Decision
A media Param (`image`, `mask`, `video`, `audio`) with `required: false` and no value prunes the nodes it binds to (its `LoadImage`) from the prompt. An input linked to a pruned node is dropped when ComfyUI's node definition lists it as optional, or when it is a V3 dynamic input (`images.image_2`, `ref_images.ref_image_1`); a node that loses a required input is pruned too, and so on. Validation reports `PRUNES_OUTPUT` when leaving such a Param out would remove an output node, and `PRUNES_BIND` when it would remove a node another Param writes to. A Test run fills an optional media Param only from a fixture named for it (`fixtures/<workflow>/<param>.*` or `fixtures/<param>.*`), so a Template ships fixtures for the references its Test run uses and the others are pruned.

## Consequences
Edit Templates expose `image_1` (required) and `image_2..image_N` (optional), each bound to its own `LoadImage`, with the graph wired so each extra loader reaches only optional or dynamic inputs (`ReferenceLatent.latent`, `TextEncodeQwenImageEditPlus.image2`, autogrow `images.*`). A Job that leaves one out reads ComfyUI's `/object_info` once to know which inputs are optional. No new Mapping vocabulary: `required` decides.
