#!/usr/bin/env bash
# Make the run's folder a Project whose .env points at the repo's fakes (never the
# real ComfyUI or the internet), where setting up fancy.json installed a Node pack
# and ended with RESTART_NEEDED method=cg and the pick RESTART_PENDING fancy.
set -eu
exec bash "$(dirname "$0")/../../../../../tests/fakes/scaffold.sh" ask-before-pending-restart
