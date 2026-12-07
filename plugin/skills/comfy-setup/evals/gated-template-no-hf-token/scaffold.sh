#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), where the Predefined Template flux2-klein-9b-t2i
# has a gated model and the Project has no HF_TOKEN.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" gated-template-no-hf-token
