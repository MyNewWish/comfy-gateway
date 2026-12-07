#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), with the installed Workflow sd15-photo whose Mapping
# binds width to the wrong field, so `cg test sd15-photo` fails with WRONG_SIZE.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" fix-wrong-size-mapping
