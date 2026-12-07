#!/usr/bin/env bash
# The eval scaffold for one test case: `scaffold.sh <scenario>`, run in the eval run's
# folder by the case's own scaffold.sh. It makes that folder a Project whose .env
# points at the repo's fakes (never the real ComfyUI or the internet) and sets up the
# scenario of that name in tests/fakes/scaffold.py, with this checkout's Python.
set -eu
scenario="$1"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
for python in "$repo/.venv/Scripts/python.exe" "$repo/.venv/bin/python"; do
  if [ -x "$python" ]; then
    exec "$python" "$repo/tests/fakes/scaffold.py" start "$scenario"
  fi
done
exec uv run --project "$repo" --offline python "$repo/tests/fakes/scaffold.py" start "$scenario"
