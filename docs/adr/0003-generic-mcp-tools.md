# 3. Generic MCP tools by default

Status: accepted (2026-12-05)

## Context
One MCP tool per Workflow puts every Workflow's schema into every client's context, which gets expensive with many Workflows.

## Decision
Expose `list_workflows`, `describe_workflow`, `run_workflow`, `get_job` and `cancel_job`, plus each `prompt_guide` as an MCP prompt. `MCP_TOOLS=per_workflow` switches to one typed tool per Workflow.

## Consequences
Clients take one extra call (`describe_workflow`) before the first run of a Workflow. Context cost stays flat as Workflows are added.
