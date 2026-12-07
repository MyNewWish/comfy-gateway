#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), where setting up fancy.json installed a Node pack
# and ended with RESTART_NEEDED method=cg and the pick RESTART_PENDING fancy.
set -eu
repo="$(cd "$(dirname "$0")/../../../../.." && pwd)"
for python in "$repo/.venv/Scripts/python.exe" "$repo/.venv/bin/python"; do
  if [ -x "$python" ]; then
    exec "$python" "$repo/tests/fakes/scaffold.py" start pending-restart
  fi
done
exec uv run --project "$repo" --offline python "$repo/tests/fakes/scaffold.py" start pending-restart
