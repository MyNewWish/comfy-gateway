#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), where the Predefined Template flux2-klein-9b-t2i
# has a gated model and the Project has no HF_TOKEN.
set -eu
repo="$(cd "$(dirname "$0")/../../../../.." && pwd)"
for python in "$repo/.venv/Scripts/python.exe" "$repo/.venv/bin/python"; do
  if [ -x "$python" ]; then
    exec "$python" "$repo/tests/fakes/scaffold.py" start gated-template
  fi
done
exec uv run --project "$repo" --offline python "$repo/tests/fakes/scaffold.py" start gated-template
