#!/usr/bin/env bash
# Start a training command on a cloud host inside a detached tmux session.
#
# Usage: scripts/cloud/start.sh user@host <training-cli-args...>
#
# The arguments go to `python -m catan_bots.training` on the host, e.g.
#   scripts/cloud/start.sh user@host resume runs/<run> \
#       --set num_workers=62 total_steps=200000000
# Training survives the SSH connection closing. Attach with
#   ssh -t user@host tmux attach -t train
# and stop it with Ctrl-C. Stopping does not save: a resume restarts from the
# last checkpoint, so up to `checkpoint_every` iterations are trained again.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 user@host <training-cli-args...>" >&2
    exit 2
fi
host=$1
shift
remote_dir=${REMOTE_DIR:-catan-bots}
session=${SESSION:-train}

args=$(printf '%q ' "$@")
command="export PATH=\$HOME/.local/bin:\$PATH; cd $remote_dir && \
uv run python -m catan_bots.training $args; \
echo; echo 'training exited; press Enter to close'; read"
ssh "$host" "tmux new-session -d -s $session $(printf '%q' "$command")"
echo "started in tmux session '$session' on $host"
echo "watch:  ssh $host 'tail -f $remote_dir/runs/*/train.log'"
echo "attach: ssh -t $host tmux attach -t $session"
