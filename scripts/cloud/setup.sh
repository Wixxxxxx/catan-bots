#!/usr/bin/env bash
# Prepare a fresh Ubuntu cloud host to train: tmux, uv, and the environment.
#
# Run on the host after push.sh, from anywhere:
#   ssh user@host catan-bots/scripts/cloud/setup.sh
#
# Prints the core count, the suggested worker count and whether CUDA is
# available, then measures collection throughput with the MLP policy.
set -euo pipefail

cd "$(dirname "$0")/../.."

if ! command -v tmux >/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq tmux
fi
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync --no-dev

workers=$(($(nproc) - 2))
uv run python -c "import torch; print('cuda available:', torch.cuda.is_available())"
echo "cores: $(nproc); suggested num_workers: $workers"
uv run python -m catan_bots.training benchmark --workers "$workers"
