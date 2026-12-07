#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), with one measured Custom text2image Workflow.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" compare-text2image-templates
