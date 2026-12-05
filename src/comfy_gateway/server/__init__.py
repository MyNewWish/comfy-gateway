"""Server: one process serving every valid Workflow over HTTP.

- `Gateway` holds what is served (validated Workflows, the `Jobs` runner, ComfyUI
  readiness and autostart) and is shared by every protocol;
- `create_app(gateway)` is the ASGI app: Bearer auth, `/files`, the OpenAI routes;
- `serve_cmd` is `cg serve`: bind rules, logs and uvicorn.
"""

from comfy_gateway.server.app import create_app
from comfy_gateway.server.gateway import Gateway, ServedWorkflow

__all__ = ["Gateway", "ServedWorkflow", "create_app"]
