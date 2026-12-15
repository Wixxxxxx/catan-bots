#!/usr/bin/env bash
# Copy run directories back from a cloud host into the local runs/ folder.
#
# Usage: scripts/cloud/pull.sh user@host [runs/<run-name>]
#
# With no run named, pulls every run on the host. Safe to repeat while
# training is running: it only adds and updates files, never deletes local
# ones. Run it before shutting the host down.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 user@host [runs/<run-name>]" >&2
    exit 2
fi
host=$1
run_dir=${2:-runs}
run_dir=${run_dir%/}
remote_dir=${REMOTE_DIR:-catan-bots}
repo_root=$(cd "$(dirname "$0")/../.." && pwd)

cd "$repo_root"
mkdir -p "$run_dir"
rsync -az "$host:$remote_dir/$run_dir/" "$run_dir/"
echo "pulled $host:$remote_dir/$run_dir into $run_dir"
