"""Server: one process serving every valid Workflow over HTTP.

- `Gateway` holds what is served (validated Workflows, the `Jobs` runner, ComfyUI
  readiness and autostart) and is shared by every protocol;
- `create_app(gateway)` is the ASGI app: Bearer auth, `/files`, the OpenAI routes,
  MCP over streamable HTTP at `/mcp`;
- `create_mcp(gateway)` is the MCP server (tools and prompts), for any transport;
- `serve_cmd` is `cg serve`: bind rules, logs and uvicorn; `mcp_cmd` is `cg mcp --stdio`.
"""

from comfy_gateway.server.app import create_app
from comfy_gateway.server.gateway import Gateway, ServedWorkflow
from comfy_gateway.server.mcp_server import create_mcp

__all__ = ["Gateway", "ServedWorkflow", "create_app", "create_mcp"]
