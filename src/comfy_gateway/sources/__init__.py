"""Sources: turn a workflow file, a Template or a URL into an API-format workflow.

`read(spec, config)` fetches and unpacks a Source (JSON, or a PNG/WebP
with an embedded workflow) into a `Source`: the raw workflow in UI or API
format, the model links it carries, and a suggested Workflow id.
`Source.node_classes` lists the node classes it needs, so callers can find the
ones ComfyUI does not know before converting; `Source.to_api(node_defs)` gives
the API-format graph (UI format is converted with ComfyUI's node definitions).
"""

from comfy_gateway.sources.convert import VIRTUAL_NODES, SourceError, ui_to_api
from comfy_gateway.sources.read import ModelLink, Source, read

__all__ = ["VIRTUAL_NODES", "ModelLink", "Source", "SourceError", "read", "ui_to_api"]
