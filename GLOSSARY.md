# Glossary

**Approval**: The user's explicit yes for something that can run code (a Node pack's repository at a commit, or a pickle Model file at a SHA-256), recorded in the Manifest. A change to the pinned repository, commit or hash voids it. Never granted by an LLM or by `--yes`.

**Bind**: A link from a Param to one input field of one node in a Workflow graph, written `<node id>.<field>` together with the node's title at generation time. A Param can have several Binds; all receive the same value.

**Catalog**: The bundled list of known models with pinned download URLs, sizes and SHA-256, used to resolve models a workflow names without a link. Seeded from IV Studio's model list.

**Custom Workflow**: A Workflow set up from the user's own workflow file or URL, or from one of ComfyUI's official templates. Its Task is guessed at setup and may be corrected in its Mapping; it never gets a fast / balanced / best_quality label and is never updated automatically.

**Data folder**: The gitignored folder (`CG_DATA_DIR`) that holds inputs, outputs, Test runs, logs and Trust reports. Never holds configuration.

**Fixture**: A bundled sample input (image, audio, video, mask) used by Test runs where a Workflow needs reference inputs.

**Job**: One execution of a Workflow requested through the API, MCP or a Test run. Has an id, a folder of outputs and a `job.json` with the final Params, resolved seed and ComfyUI prompt id.

**Manifest**: The per-Workflow record of everything needed to recreate its environment: models (URL, size, SHA-256, destination), Node packs (repo, commit), scan results and Approvals.

**Mapping**: The per-Workflow file that defines the Workflow's public interface: kind, Params with their Binds and constraints, named outputs, `prompt_guide` and test overrides. Users may edit it; edits survive re-running setup.

**Node pack**: A ComfyUI custom node repository, installed from a zip pinned to a commit. _Avoid_: plugin, extension.

**Param**: A named, typed input of a Workflow as clients see it (prompt, width, seed, images, duration, ...), with default and limits. An optional media Param (`required: false`) left unset is pruned: the nodes it binds to, and the inputs linked to them, are removed from the prompt (ADR 0006).

**Predefined Template**: A curated, tested Template shipped with `cg`, set up with `cg setup template:<name>`. Its `template.json` names the Tasks it serves, a label within each Task (`fast`, `balanced`, `best_quality`), a one-line `pick_if`, a `version` used to detect updates, its `provenance` (the ComfyUI official template it came from and, for one ported from iv-studio, the iv-studio graph or family) and optionally a `manifest` seed (`min_vram_gb`, `node_packs`) written into the Manifest of each Workflow set up from it.

**Project folder**: The user-owned, committable folder created by `cg init` holding `.env`, launch scripts and Workflows. Runs without any LLM.

**Source**: What `cg setup` starts from: a workflow file (UI or API format), a Template, or a URL.

**Task**: What the user wants to make, one of six fixed categories: `text2image`, `image2image`, `text2video`, `image2video`, `text2audio`, `reference2audio`. A Workflow can serve several. Separate from the Mapping's `kind`, which is the output type.

**Template**: A ready-made Source, either one of ComfyUI's official templates (set up as a Custom Workflow) or a Predefined Template.

**Test level**: How big a Test run is: `skip` (no run; the Workflow is untested), `quick` (video 1 s, image about 1K, audio 5 s), `standard` (the Task's reference job: video 5 s at 768 px on the long side, image 1024x1024, audio 30 s) or `full` (standard, then a large run: video 5 s at 1080p, image 2K; running out of memory there is reported, not a failure). The last level passed is kept in the Workflow folder (`tested.json`); a Workflow with none is **untested**, still served but marked so in the API and MCP model lists.

**Test run**: A Job started by `cg test` with test overrides and Fixtures (and the overrides of its Test level, if any), which passes only if outputs exist with the right type and dimensions and a different seed changes the output.

**Transform**: One of a closed set of value conversions applied between a Param and its Bind (mul, round_to, clamp, from_size, enum_map).

**Trust report**: The evidence gathered before anything that can run code is installed: provenance links, static scan hits, scanner results and a low / review / high verdict. Informs an Approval; never replaces it.

**Workflow**: A ComfyUI graph in API format plus its Mapping and Manifest, stored as one folder in the Project folder and exposed as one model / tool by the server.
