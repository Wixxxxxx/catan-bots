# Cloud training

How to run self-play training on a rented Linux host instead of the Mac.

## Pick the machine for the bottleneck

Training is limited by game collection, which runs on CPU worker processes,
one per core. The GPU only speeds up the PPO update.

- **MLP runs:** rent the most cores per dollar: a CPU-optimized VM with 32
  to 96 vCPUs. GPU clouds such as Lambda or Prime Intellect work, but the GPU
  is mostly idle. The update is not free, though: on the M5 Pro it took
  about 1.0 s of each 3.0 s iteration, and workers wait while it runs. On a
  host with many more cores, collection shrinks and the update becomes a
  larger share, so if the host has a GPU, set `update_device=cuda`.
- **Graph runs:** the update is about 75% of each iteration on the M5 Pro,
  so a CUDA GPU helps. Choose a GPU instance with as many vCPUs as possible,
  since collection still needs the cores.

A cloud vCPU is usually a hyperthread and slower than an M5 Pro core, so do
not assume linear scaling. `setup.sh` runs `benchmark` on the host; compare
its numbers with the Mac's (about 37.9k decisions/s with 14 workers for the
MLP) before committing to a long run.

Use an x86-64 Ubuntu image with SSH access. The scripts assume `sudo` and
`apt-get` for installing `tmux`.

## Steps

Run these from the repo root on the Mac. `HOST` is `user@ip` from the
provider's console; add your SSH public key when creating the instance.

```bash
HOST=ubuntu@203.0.113.10

# 1. Copy the code, and the run to continue if there is one.
scripts/cloud/push.sh "$HOST" runs/selfplay-4p-m5pro-20261125-032305

# 2. Install uv and dependencies, then benchmark the machine.
ssh "$HOST" catan-bots/scripts/cloud/setup.sh

# 3. Start training in tmux. Use the worker count setup.sh suggested.
scripts/cloud/start.sh "$HOST" resume runs/selfplay-4p-m5pro-20261125-032305 \
    --set num_workers=62

# 4. Watch progress.
ssh "$HOST" 'tail -f catan-bots/runs/*/train.log'

# 5. Copy results back (safe to repeat during the run), then shut down.
scripts/cloud/pull.sh "$HOST"
```

To start a new run instead, pass `train --config <file> --set ...` to
`start.sh`.

## Settings to override on the host

- `num_workers`: the configs say 14 for the M5 Pro. Use the core count
  minus two.
- `update_device`: the graph config says `mps`, which does not exist on
  Linux and stops the run at start. Set `update_device=cuda` on a GPU host,
  or `cpu` otherwise.
- `total_steps`: the configs budget 1B decisions. Set a smaller target,
  such as `total_steps=200000000`, to stop at a milestone.

`resume` saves overrides back into the run's `config.json`.

## Cost hygiene

- Training stops at `total_steps` but the host keeps billing. Pull the run
  and terminate the instance when it finishes.
- Checkpoints are written every 25 iterations. Pull periodically so a lost
  instance costs at most the work since the last pull.
- After pulling, the local copy is the current one. `push.sh` refuses to
  overwrite a run the host already has unless `FORCE=1` is set.
