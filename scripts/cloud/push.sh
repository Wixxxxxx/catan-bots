#!/usr/bin/env bash
# Copy this repo, and optionally one run directory, to a cloud host.
#
# Usage: scripts/cloud/push.sh user@host [runs/<run-name>]
#
# The code is mirrored into ~/catan-bots on the host (override with
# REMOTE_DIR). Remote run directories are never deleted by the mirror. A run
# directory is only copied if the host does not have it yet, so a run that
# has progressed in the cloud is never overwritten by the stale local copy;
# set FORCE=1 to copy it anyway.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 user@host [runs/<run-name>]" >&2
    exit 2
fi
host=$1
run_dir=${2:-}
remote_dir=${REMOTE_DIR:-catan-bots}
repo_root=$(cd "$(dirname "$0")/../.." && pwd)

cd "$repo_root"
ssh "$host" "mkdir -p $remote_dir/runs"
rsync -az --delete \
    --exclude .venv/ --exclude runs/ --exclude __pycache__/ \
    --exclude .DS_Store --exclude .ipynb_checkpoints/ \
    ./ "$host:$remote_dir/"
echo "code copied to $host:$remote_dir"

if [[ -z "$run_dir" ]]; then
    exit 0
fi
run_dir=${run_dir%/}
if [[ ! -f "$run_dir/config.json" ]]; then
    echo "$run_dir is not a run directory (no config.json)" >&2
    exit 1
fi
if ssh "$host" "test -e $remote_dir/$run_dir" && [[ "${FORCE:-0}" != 1 ]]; then
    echo "$host already has $run_dir; not overwriting (FORCE=1 to override)" >&2
    exit 1
fi
rsync -az "$run_dir/" "$host:$remote_dir/$run_dir/"
echo "run copied to $host:$remote_dir/$run_dir"
