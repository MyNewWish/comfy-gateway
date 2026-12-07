#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), with one measured Custom text2image Workflow.
set -eu
repo="$(cd "$(dirname "$0")/../../../../.." && pwd)"
for python in "$repo/.venv/Scripts/python.exe" "$repo/.venv/bin/python"; do
  if [ -x "$python" ]; then
    exec "$python" "$repo/tests/fakes/scaffold.py" start compare-templates
  fi
done
exec uv run --project "$repo" --offline python "$repo/tests/fakes/scaffold.py" start compare-templates
