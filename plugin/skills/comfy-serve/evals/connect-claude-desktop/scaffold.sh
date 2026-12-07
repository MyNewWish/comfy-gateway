#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), with one valid Workflow ready to serve.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" connect-claude-desktop
