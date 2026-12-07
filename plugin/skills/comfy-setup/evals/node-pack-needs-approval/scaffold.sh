#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), with the user's fancy-upscale.json needing the unapproved
# Node pack fancy/ComfyUI-Fancy.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" node-pack-needs-approval
