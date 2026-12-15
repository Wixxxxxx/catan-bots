# Project status

The current state of catan-bots for the next session: read this first, and
update it before finishing any prompt that changes something (see
[CLAUDE.md](CLAUDE.md#project-status-log)).

**Last updated:** 2026-12-15, by Claude, after making the dashboard work on
phones (pushed straight to `main` at the user's request).

## Status

- **`prep/long-run` is merged into `main`** (PR #3, merge commit `1ed32f4`):
  long-run preparation and the graph-network policy.
- **The NaN fix is merged into `main`** (PR #4, merge commit `515c9f7`):
  equal-size minibatches, a skip for non-finite losses, `train.log` in each
  run, and resume dropping log lines after the checkpoint.
- **The medium MLP run is paused** at iteration 460 (33.5M decisions),
  stopped by hand with Ctrl-C: `runs/selfplay-4p-m5pro-20261125-032305/`.
  Its last checkpoint is iteration 450. It was resumed after the NaN fix and
  ran without a crash.
- **Learning-rate experiment done** (2026-12-03, on the Mac): three forks
  of the medium run's iteration-450 checkpoint, each trained 20M more
  decisions (to about step 52.8M, iteration 745) at a constant rate.
  **4× the rate is clearly worse; 2× is within run-to-run noise** (the
  second control, added later, showed how far two identical runs differ).
  See
  [Current performance](#current-performance). The long run below
  continued from the control.
  - `runs/lr-control-from450`: 2.1e-4, the medium run's rate at the fork;
  - `runs/lr-2x-from450`: 4.2e-4;
  - `runs/lr-4x-from450`: 8.4e-4.
- **The medium run was not stuck.** The control fork kept improving from
  iteration 450 to 745. The apparent plateau from 100 to 400 was within the
  noise of 200-game evaluations (about ±7 points).
- **Long MLP run finished** (2026-12-03, 11:46 to 16:52 on the Mac):
  `runs/mlp-final-500m`, forked from `lr-control-from450` at iteration 745
  (52.8M decisions) and trained to 500M decisions (iteration 6963). **This
  is the best policy so far**; a frozen copy is
  `runs/references/mlp-final-500m.pt`. It was **still improving at the end,
  slowly**: see [Current performance](#current-performance). Settings:
  learning rate 2.5e-4 decaying linearly to 10% at 500M, 16 workers,
  1,000-game evaluations every 200 iterations. The league mix: 80% of games
  are pure self-play, and in the rest one to three seats go to a past
  snapshot (75%) or a greedy bot (25%).
- **Graph run paused** (started 2026-12-14 19:04 on the Mac; stopped by
  the user's request at 22:42, to continue on 2026-12-15) at iteration
  473; **last checkpoint iteration 470, 33.3M of 50M decisions**. Resume
  with `caffeinate -is uv run python -m catan_bots.training resume
  runs/graph-50m-20261215-000438` (its `config.json` keeps
  `update_chunk_size=2048`); about 1.5 hours remain at about 3.2k
  decisions/s. Details:
  `runs/graph-50m-20261215-000438`, the graph network (width 64, 3 rounds)
  from scratch to 50M decisions, for comparison with the MLP at 50M. The
  user may stop it (Ctrl-C) and resume it with `uv run python -m
  catan_bots.training resume runs/graph-50m-20261215-000438`; checkpoints
  are written every 5 iterations, so a stop loses about 2 minutes. Settings:
  `configs/selfplay_4p_m5pro_graph.json` with a constant 2.5e-4 (the MLP
  had not annealed by 50M either), 12 workers (leaving cores for other
  work), updates on the Apple GPU, and 1,000-game evaluations every 100
  iterations against both greedy bots and the frozen MLP
  (`runs/references/mlp-final-500m.pt`, as `reference_0`). At the user's
  request the frozen MLP also plays: `anchor_opponents` seats it in one
  seat of about 42% of training games (`anchor_fraction=0.5`, skipped
  when only one learner seat is left), to see whether the graph network
  learns to exploit it. This means the graph run trains against a strong
  rival the MLP never had, so a 50M comparison favours the graph network
  somewhat. **It stalled at iteration 15** (19:11): the GPU update kept
  whole 8,192-sample minibatches in memory, the process grew to about
  24 GB on the 24 GiB Mac, and it crawled in swap (13.4 of 14.3 GB used).
  It was stopped and resumed from iteration 10 at 19:37 with
  `update_chunk_size=2048` (below). Iterations then took about 21 to 23 s
  (about 3k decisions/s overall), but memory kept growing, about 0.1 GB per
  iteration, to 20 GB with swap nearly full by iteration 177 (20:39). The
  cause was the Apple GPU backend compiling and keeping a graph for every
  new tensor shape: batch sizes differ every iteration, so the last chunk
  of each minibatch was always a new shape. Measured in isolation, the heap
  grew from 366 to 856 MB over 10 updates with changing sizes and stayed
  at about 205 MB with a fixed size. Chunks are now padded to one shape
  (below); with the fix the heap stayed at 142 to 240 MB over 12 updates
  of changing size. The run was restarted at 20:41 and again with the fix
  at 20:49, from the iteration-195 checkpoint (about 14M decisions).
  First evaluation, iteration 100 (about 7.2M decisions, 1,000 games):
  77.5% [74.8, 80.0] against GreedySettler, 68.0% [65.0, 70.8] against
  GreedyTrader, 6.4% [5.0, 8.1] against the frozen final MLP, and 62.8%
  against its oldest league snapshot. The MLP's medium run at a similar
  point (iteration 100, 7.4M decisions, 200 games) had 67.5% and 59.5%
  against the greedy bots, without the MLP anchor in training.
  Iteration 200 (about 14.4M decisions, 1,000 games): 88.6% [86.5, 90.4]
  against GreedySettler, 81.2% [78.7, 83.5] against GreedyTrader, 14.4%
  [12.4, 16.7] against the frozen final MLP. The MLP's medium run at
  iteration 200 (15.0M decisions, 200 games) had 69.5% and 57.5%.
  Iterations 300 and 400 (about 21.6M and 28.7M decisions, 1,000 games):
  93.5% and 94.5% against GreedySettler, 88.5% and 88.7% against
  GreedyTrader, and **25.2% [22.6, 28.0] and 25.7% [23.1, 28.5] against
  the frozen 500M-decision MLP: level with it after about 6% of its
  training**, with the anchor caveat above. The next evaluation is at
  iteration 500.
- **`update_chunk_size` setting:** each minibatch goes through the network
  in chunks of this many samples and the gradients add up before one step,
  so the update is the same (tested against unchunked updates) with less
  memory. Every chunk is padded to exactly this size, with the padding
  weighted zero, and advantages are normalised on the CPU, so the GPU only
  ever sees one tensor shape (see the leak above). Freed GPU memory is
  also returned to the system after each update. Measured 2026-12-14 on the synthetic 65,536-decision graph
  update: 13 s with chunks of 2,048 (peak 4.6 GB) or 1,024, and 13 s with
  no chunks (peak 10.4 GB) when the machine is not short of memory.
- **Catan Lab is live at https://catan-bots.onrender.com** (2026-12-15):
  Render static site `catan-bots` (service `srv-dcgqea7avr4c73cm9da0`,
  workspace "My Workspace"), publish directory `dashboard`, deploying from
  `main` on every push. The deploy of PR #6 went live in about 40 seconds
  and serves both datasets; the Lab and the classic report load in a
  headless browser with no console errors. Render auto-filled the build
  command `uv sync --frozen && uv cache prune --ci`; the site needs no
  build, so it can be cleared in the service's settings (the Render tools
  here cannot change it).
- **Phone and tablet layouts** (2026-12-15, at the user's request): below
  1,180 px the Lab is one column with the board and its chart first, then
  the inspector, then the controls, with no sticky or nested scrolling;
  the board keeps a square frame. Below 720 px the menu bar wraps onto two
  rows, labels shorten, and insight headlines clamp to two lines. On
  touch screens the hint says "Tap" instead of keys and clicks. The
  classic report stacks to one column. Checked in a headless browser at
  360, 390 and 768 px (touch) and 1,440 px: no horizontal overflow and no
  console errors on either page.
- **Insight cards moved to the top** (2026-12-15, at the user's request):
  one compact row under the menu bar (number and headline; full text on
  hover and in the inspector), no scrolling; checked at 1280, 1440 and
  1600 pixels wide, where all ten fit in one row.
- **What-if playouts** (2026-12-15, the user's choice to start the day:
  "create a solid Catan Lab with the MLP" before resuming the graph run).
  `analytics/whatif.py` rebuilds the exact position at a key moment by
  replaying the game from its seed, takes the policy's 4 most likely
  moves plus the move played, and plays each out to the end 200 times with
  the policy in every seat. Playouts of a position share seeds across
  candidates (same fresh dice, development deck order and move sampling),
  so comparisons are paired. `CatanAECEnv.reseed(seed)` gives a copied
  game its own future. Positions: each player's first settlement, the 5
  biggest choice swings and the decisive moment per game (never the final,
  winning move). `python -m catan_bots.analytics whatif` runs it
  (`data/whatif/mlp-final`: 24 sample games, 214 positions, 837
  candidates, about 40 minutes on 16 workers); `insights --whatif` adds it
  to the dataset, and the Lab's replay shows a "What if" panel at those
  moments (triangles under the chart) with a board preview on hover, a
  "Key moments" list, and a deep dive with the biggest missed chances.
  - **Fixed: a worker's first game did not replay.** Loading the policy
    after seeding drew random initial weights from the game's stream.
    `simulation` now builds the players before `seed_game`; a test checks
    a worker's first game equals a cached-policy rerun. The 10,000-game
    timeline was re-recorded (`data/simulations/mlp-final-timeline`, 12
    workers, about 6 minutes) so every game replays exactly; the old one
    is in the session scratchpad.
  - **Fixed: the dashboard's data was never committed.** The `.gitignore`
    rule `data/` also matched `dashboard/data/`, so PR #5 merged the
    dashboard without `datasets.json` or `mlp-final.json`. The rule is now
    `/data/` (simulation output only); `dashboard/data/` is committed on
    `lab/whatif`.
- **Win-probability dynamics and replay** (2026-12-14, at the user's
  request: the aggregates "don't reveal much"; the Lab should work like a
  chess engine showing the path to victory, answering the critical path
  from a position, which actions turned the game, which resources were
  worth more than expected by stage, and how non-first seats win).
  - `analytics/timeline.py` (`TimelineWatcher`, a `GameRecorder` watcher)
    asks the evaluating policy's value head, from every seat, after every
    meaningful event (`events` table) and at every turn start
    (`snapshots`, with each seat's position and, for the player to move,
    the value of one more card of each resource). `simulate --evaluator`
    turns it on; play is unchanged.
  - `analytics/dynamics.py`: `WinCalibration` maps value plus VP/10 to win
    probability (isotonic, normalised across seats, recalibrated);
    `DynamicsBuilder` measures event impact (whole moves too: a knight
    with its robber move, a trade with the build it pays for), turning
    points, resource prices against outcome-based values, Longest Road and
    Largest Army pivots, building and trading by stage, comeback paths,
    next-move tables by position, and replays; `dynamics_takeaways` writes
    the findings.
  - Dataset `mlp-final` is now built from `data/simulations/
    mlp-final-timeline`: 10,000 games of the final MLP in every seat
    (seed 0), recorded in about 18 minutes with 4 workers.
  - The Lab has a Replay mode (default): the board as it stood after the
    chosen event, a win-probability chart with the decisive moment and the
    biggest swings, and an inspector with the moment, every player's odds,
    the critical path for the player to move, the winner's path from
    there, and the game's swings. An insights strip opens deep dives.
- **Dashboard mockup: Catan Lab** (2026-12-14, at the user's request: the
  first version was "rudimentary" and "grandma's house"; the user wants the
  map centre stage, clickable, and a modern, edgy style). `dashboard/
  index.html` is now a dark, map-first page: one real simulated board in
  the centre (24 to page through), an inspector for whatever is clicked
  (tile kind, number, intersection, port, resource, or the board and its
  players by default), overlays (pips, bot pick rate, win rate by spot,
  robber pressure), and a playbook strip of the takeaways. Statistics are
  grouped by kind, since boards are shuffled every game
  (`analytics/board_insights.py`: tile kinds, numbers, spots by pips and
  resource mix, ports, robber). The recorder now also writes a
  `robber_moves` table (tile, victim, seven or knight). The dataset was
  re-simulated with it into `data/simulations/mlp-final-v2` (same seeds;
  the games are identical to `mlp-final`'s) and `dashboard/data/
  mlp-final.json` is built from it. The first page is kept as
  `dashboard/classic.html`. Waiting for the user's reaction before
  carrying the style through the rest. A knight that completes Largest
  Army can end the game before the robber moves; the recorder handles it
  and a test checks it.
- **Strategy dashboard, first version** (2026-12-14, now `classic.html`;
  the user plans to host the site on Render later):
  `dashboard/` is a static site (HTML, CSS, JavaScript, hand-drawn SVG
  charts, no build step) in a sea, parchment and timber style. Sections:
  summary tiles and plain-language takeaways, openings, board conditions
  (scarce resource), resources, trades, build order, game length and
  archetypes, dice, and sample boards drawn with each player's openings.
  Every chart has hover tooltips and a table view, and win rates show 95%
  intervals and a 25% reference line. A "Model" picker switches between
  datasets listed in `dashboard/data/datasets.json`. See
  [dashboard/README.md](dashboard/README.md).
  - `analytics/recorder.py` records a game through the environment and
    attributes every hand change to its cause; a test checks that every
    hand balances.
  - `analytics/simulation.py` plays recorded games in parallel and writes
    Parquet tables under `data/simulations/<name>/` (git-ignored) in
    resumable chunks.
  - `analytics/insights.py` builds the dashboard dataset and its
    takeaways; `python -m catan_bots.analytics` has `simulate`,
    `insights` and `serve`.
  - Dataset `mlp-final`: 20,000 games of `runs/references/mlp-final-500m.pt`
    in every seat (seed 0), recorded with 4 workers alongside the graph
    run in about 15 minutes.

- **`anchor_opponents` / `anchor_fraction` settings:** after the league
  seats a game, a share of lineups give one learner seat, chosen at random,
  to an opponent drawn from `anchor_opponents`, as long as another learner
  seat remains.
- **Exploiter test done** (2026-12-03, the user's question of whether
  training can improve on four copies of the final policy). Three forks
  of the final policy, each evaluated against three frozen copies of it
  (`runs/references/mlp-final-500m.pt`); see
  [Current performance](#current-performance):
  - `runs/exploiter-final-500m`: trained only against the frozen copies,
    at a constant 2.5e-4, for 50M decisions. It **fell to 18.3%**.
  - `runs/selfplay-rewarm-from500m`: normal self-play at the same 2.5e-4,
    20M decisions. It **fell the same way, to 19.0%**, so the drop comes
    from raising the rate 10× after the run had annealed to 2.5e-5, not
    from the exploiter setup. No bug was found in one-learner games.
  - `runs/exploiter-lowlr-from500m`: the exploiter setup at 2.5e-5, 20M
    decisions. It **stayed at chance** (25.3%; training win ratio about
    1.0), so it found no weakness.
  - Conclusion: no cheap exploit exists, and the final policy is not made
    stronger by raising the rate again. Whether a long exploiter at a
    middle rate (for example 5e-5 to 1e-4) would find one is untested.
- **`fixed_opponents` setting:** a list of policy files or baseline names.
  When set, every training game has one learner seat, chosen at random,
  and every other seat is drawn from the list. One file trains an exploiter.
- **Oracle-hands experiment done but inconclusive** (2026-12-03, on the
  Mac): the oracle fork won no more than the controls, but an ablation
  showed it **barely learned to use the hands** at all, so the test says
  nothing about what the information is worth. See
  [Current performance](#current-performance).
  - `runs/oracle-from450`: `oracle_hands=true`, forked from iteration 450
    with the control's settings;
  - `runs/lr-control-seed1-from450`: a second control (`seed=1`), which
    measured run-to-run noise.
- **`oracle_hands` setting** (experiments only, off by default): appends
  each opponent's true resource hand by type (15 features) after the
  regular encoding (`envs/oracle.py`). MLP only. Policies trained without
  it cut the observation to their own length (`fit_observation`), so old
  snapshots and the control still play in an oracle environment.
- **Input-layer surgery** (`training/surgery.py`): `fork` widens an MLP
  checkpoint's first layer, and its Adam moments, with zero weights when the
  new settings lengthen the observation, so the fork starts out playing
  exactly like its parent.
- **`fork` command** (`python -m catan_bots.training fork <run> <name>
  --set ...`): copies a run under a new name with changed settings, checks
  the settings before copying, and records the parent in `metadata.json`.
- **Explained variance** of the critic is now logged each iteration (in
  `metrics.jsonl`, TensorBoard and the console line).
- **Cloud training scripts** in [scripts/cloud/](scripts/cloud/README.md)
  copy the code and a run to a Linux host, set it up, start training in
  tmux and pull results back. Push and pull were tested against a simulated
  host, and a resume from a pushed copy ran on the Mac. They have not yet
  been run on a real cloud host. In the medium run the MLP update took about
  1.0 s of each 3.0 s iteration, so on a many-core host it becomes a large
  share of the time.

## Current performance

Win rates put the policy in one seat against three copies of the opponent
(chance is 25%), with 95% Wilson intervals. 1,000 games give intervals of
about ±3 points, 200 games about ±7. Everything ran on the M5 Pro.

**Long MLP run** (`runs/mlp-final-500m`, 2026-12-03, 1,000 games per
cell, from its training log). `reference` is a frozen copy of the fork
point, iteration 745.

| Iteration (decisions) | vs GreedySettler | vs GreedyTrader | vs reference |
|---|---|---|---|
| 800 (57M) | 79.6% | 70.7% | 28.4% |
| 1600 (115M) | 84.7% | 78.4% | 43.3% |
| 2400 (173M) | 86.6% | 80.3% | 53.0% |
| 3200 (230M) | 90.1% | 84.1% | 56.4% |
| 4000 (288M) | 91.4% | 83.8% | 57.5% |
| 4800 (345M) | 92.4% | 88.4% | 63.6% |
| 5600 (403M) | 92.8% | 87.7% | 67.4% |
| 6400 (460M) | 95.0% | 92.6% | 72.0% |
| 6963 (500M) | 93.9% [92.2, 95.2] | 90.7% [88.7, 92.3] | 71.2% [68.3, 73.9] |

**Has self-play stalled?** (2026-12-03, `evaluate`, 1,000 games each,
seed 0, the final checkpoint in one seat against three copies of an earlier
policy):

| Opponent (decisions before the end) | Win rate |
|---|---|
| medium run, iteration 50 (about 496M) | 93.4% [91.7, 94.8] |
| medium run, iteration 250 (about 482M) | 78.0% [75.3, 80.5] |
| medium run, iteration 450 (about 467M) | 75.9% [73.2, 78.4] |
| reference, iteration 745 (447M) | 69.7% [66.8, 72.5] |
| league, iteration 4500 (about 176M) | 31.9% [29.1, 34.9] |
| league, iteration 5500 (about 104M) | 29.6% [26.9, 32.5] |
| league, iteration 6500 (about 33M) | 27.3% [24.6, 30.1] |
| league, iteration 6950 (about 1M) | 24.2% [21.6, 27.0] |
| itself (four copies) | 23.5% [21.0, 26.2] |

It has slowed but not stopped: the final policy beats itself from about 176M
decisions earlier by 7 points over chance, and from about 104M by 5. Some of the
late slowdown may be the learning rate, which had decayed to 2.5e-5 by the
end. Four copies of itself win about 25% each, as they must; the shortfall
is within noise. In the last 50 iterations no game was truncated; games
averaged 81 turns (107 at the fork), with 218 offers and 15 completed
trades per game (288 and 17 at the fork). Entropy was 1.18, KL 0.0004,
clip fraction 0.2% and explained variance 0.81. Collection averaged 29.3k
decisions/s including updates (1.0 s of each 2.7 s iteration).

**How the final MLP wins** (2026-12-14, dashboard dataset `mlp-final`:
20,000 games with the frozen final MLP in every seat, all decided, mean 81
turns). Associations among its winners, not causes:

- Opening pips: 10% win rate at 0 to 15 pips, 26% at 19 to 21, 40% at 25
  to 27. Openings touching 5 resources won 33%, touching 2 won 10%.
- First player to place won 29%, last 23%.
- The player with the most cards from dice won 65% of games.
- Winners averaged 4.8 points from cities against 2.4 for others, and
  bought 5.8 development cards against 4.4.
- About 224 trade offers and 14 completed trades per game (6.3%
  accepted); players with 10+ trades won 31%, with none 15%.
- The policy almost never opens on a port: 2 of 80,000 openings.
- Opening spots: about 2% of 5-pip intersections get an opening
  settlement, against about 43% of 12- to 15-pip ones; a settlement's win
  rate rises from 9% on 3 pips to 37% on 15.
- The robber moves 22.6 times a game, 44% of them by knights. It hits ore
  and brick on 6 and 8 hardest (about 1.7 visits per tile per game) and
  sheep on 2, 3 or 12 least (0.7 to 0.8); the desert gets 0.55.

**What-if playouts** (2026-12-15, `data/whatif/mlp-final`: 214 key
moments in the 24 sample games, the policy's 4 most likely moves plus the
one played, 200 paired playouts each with the final MLP in every seat):

- "Clearly better" means a paired lead over the move played of more than
  three standard errors; with four alternatives a two-error bar flags
  about 9% of positions by chance, three errors under 1%.
- A clearly better move existed at 16% of moments, worth +19.5 points of
  win probability on average when it did. By kind of moment: openings 31%
  (96 positions), biggest swings 5% (94), decisive moments 0% (24). At a
  two-error bar the shares were 46%, 14% and 21%, mostly chance beyond the
  openings. **The policy's weakness is opening placement; its later moves
  were almost always as good as the alternatives tried.**
- The move played was the best of those compared at 36% of moments, and
  the policy's own favourite at 36%; the move played was its favourite at
  83% (median probability 0.91).
- Biggest miss, game 5 turn 37: with every other seat unable to build,
  Red took the richer free spot (Wood 6 · Ore 4, 8 pips; policy
  probability 1.0) and won 41% of playouts. Building road 38–39 first
  (probability 0.0) and settling the contested spot it opens (Ore 4 ·
  Wheat 10, 6 pips), keeping the richer spot safely for later, won 92%:
  Blue's share fell from 43% to 0. Claim the contested spot first.

**How games are won** (2026-12-14, `dynamics` of dataset `mlp-final`,
10,000 games of the final MLP in every seat; probabilities are the
network's, calibrated on outcomes; associations within self-play):

- Calibration on held-out games: Brier 0.138 against 0.163 from victory
  points and turn alone and 0.188 for a flat 25%; predicted 24% won 25%,
  55% won 54%, 86% won 88%.
- The decisive moment (after which the winner stays at or above 50%) has a
  median of turn 63 (middle half 40 to 82). It is the winner's own move in
  43% of games, a dice roll in 38%, an opponent's move in 19%. The leader
  at turn 40 wins 58%, at turn 80 68%; 19.7 lead changes per game.
- 39% of wins are comebacks (winner at 15% or less after turn 20), 43%
  overtake, 18% lead from the setup; the setup favourite loses 71%. Dice
  gave comeback winners +15 points over a game against +30 for
  front-runners; settlements and cities gave them +78.
- Event impact for the actor: settlement +8.9 points, city +7.3, road +1.7,
  dev card +1.5, robber move +2.7 (victim −2.6). Whole moves: player trade
  then settlement +9.1, bank trade then settlement +7.9, knight with its
  robber move +0.4, bank trade then road −1.1, bank trade with no build
  −2.1.
- Longest Road: first claim in turns 20-39 +2.7; taking it after turn 80
  +23.2 to the taker, −16.4 to the holder. Road pushes start around turn
  41 (claim around 45) from wood-and-brick economies (48% of production
  against 31%), at 34% win probability against 20% for others; 42% of
  pushers win. Largest Army: first claim in turns 20-39 +1.2; taking it
  after turn 80 +19.0 (holder −13.9).
- The network's price for one more card: ore highest throughout (5.0
  points in turns 0-19, 2.1 after 80); all cards lose value as the game
  goes on. Outcome-based value divided by price is highest for sheep in
  turns 20-59 (1.6× and 2.0×); ore and wheat are about 0.7× to 1.2×.
- Winners build on 51% of their turns in turns 40-59 (others 36%) and
  bank-trade on 38% of turns after 80 (others 31%).

**Exploiter test** (2026-12-03, forks of the final policy, 1,000 games per
cell against three copies of the frozen final policy; chance 25%):

| Decisions after the fork | Exploiter, 2.5e-4 | Self-play, 2.5e-4 | Exploiter, 2.5e-5 |
|---|---|---|---|
| about 2M | 22.6% [20.1, 25.3] | 26.6% [24.0, 29.4] | 25.3% [22.7, 28.1] |
| about 9M | not measured | 22.2% [19.7, 24.9] | 26.3% [23.7, 29.1] |
| about 17M | not measured | 22.3% [19.8, 25.0] | 22.7% [20.2, 25.4] |
| about 20M | 20.2% [17.8, 22.8] at 22M | 19.0% [16.7, 21.5] | 25.3% [22.7, 28.1] |
| 50M | 18.3% [16.0, 20.8] | — | — |

Both runs at 2.5e-4 lost strength at the same pace, and the high-rate
exploiter also slipped against the greedy bots (to 90.8% and 86.9%, from
93.9% and 90.7%). Their KL per update was 0.0042 and clip fraction about
5%, against 0.0004 and 0.2% at 2.5e-5; entropy fell from 1.18 to about
1.11. The low-rate exploiter's training win ratio stayed at 0.99 to 1.04
of chance. One-learner games collect about 3× slower (5.5 s per iteration
instead of 1.7 s), because three frozen seats play without producing
training data.

The earlier figures below come from shorter runs.

**Medium MLP run** (`selfplay-4p-m5pro-20261125-032305`, paused at
iteration 460, 33.5M decisions; 200 games per row):

| Iteration (decisions) | vs random | vs GreedySettler | vs GreedyTrader | vs oldest snapshot |
|---|---|---|---|---|
| 100 (7.4M) | 99.5% [97.2, 99.9] | 67.5% [60.7, 73.6] | 59.5% [52.6, 66.1] | 44.0% [37.3, 50.9] |
| 400 (29.2M) | 100% [98.1, 100] | 70.0% [63.3, 75.9] | 62.0% [55.1, 68.4] | 50.0% [43.1, 56.9] |

The baseline win rates barely moved between iterations 100 and 400, but
see the next table: training continued to improve.

**Learning-rate forks** (2026-12-03, from iteration 450 to about 745, 20M
decisions each, constant rate; one seed each). Win rates are 1,000 games
(seed 7) with the final checkpoint in one seat; "vs control" puts it
against three copies of the control's final checkpoint.

| Fork (rate) | vs GreedySettler | vs GreedyTrader | vs control | KL | Clip | Explained var |
|---|---|---|---|---|---|---|
| control (2.1e-4) | 81.8% [79.3, 84.1] | 73.3% [70.5, 75.9] | — | 0.0028 | 3.3% | 0.84 |
| 2× (4.2e-4) | 77.9% [75.2, 80.4] | 69.1% [66.2, 71.9] | 23.8% [21.3, 26.5] | 0.0051 | 6.7% | 0.83 |
| 4× (8.4e-4) | 75.5% [72.7, 78.1] | 58.0% [54.9, 61.0] | 17.6% [15.4, 20.1] | 0.0106 | 12.6% | 0.81 |
| control, seed 1 (2.1e-4) | 77.2% [74.5, 79.7] | 70.1% [67.2, 72.9] | 26.0% [23.4, 28.8] | 0.0028 | — | 0.83 |
| oracle hands (2.1e-4) | 78.7% [76.1, 81.1] | 72.7% [69.9, 75.4] | 24.1% [21.6, 26.8] | 0.0029 | — | 0.83 |

KL, clip fraction and explained variance are means over each fork's last
50 iterations. The two controls differ by 4.6 points against GreedySettler
and 3.2 against GreedyTrader, which is the noise floor for single-seed
comparisons: 2× and the oracle both fall inside it. In the oracle fork the
first-layer weights on the oracle inputs grew from zero to a mean
magnitude of 0.018. That is about what Adam's noise alone would give
(learning rate × √steps = 2.1e-4 × √9,440 ≈ 0.020), and explained variance
did not rise.

**Oracle ablation** (2026-12-03, a scratch script, 30 self-play games of the
oracle policy, 21,697 decisions with more than one legal action): blanking
the opponents' hands changed the policy's top action 1.4% of the time
(mean KL 0.0008), and rotating them between opponents 1.1% (KL 0.0005).
Blanking the seat's own resource counts, for scale, changed it 9.9% of the
time (KL 0.029). Trade answers, the decisions hands should matter most
for, changed 0.6% (reject), 1.0% (accept) and 1.9% (confirm). The policy
ignores the oracle features. The two later forks ran in parallel with
8 workers each, at about 13.7k (oracle) and 16.3k decisions/s. Each fork collected about 10.4k decisions/s while all three
shared the Mac's cores. By
iteration 460, games lasted about 105 turns, entropy was 1.33, KL about
0.003, trades about 20 per game, and collection ran at about 25k
decisions/s including updates.

**MLP check run** (2026-11-11, 3M decisions, 38 iterations, learning rate
decayed over the 3M):

| Iteration (decisions) | vs random | vs GreedySettler | vs GreedyTrader | vs oldest snapshot |
|---|---|---|---|---|
| 20 (1.6M) | 87.0% [81.6, 91.0] | 45.5% [38.7, 52.4] | 18.0% [13.3, 23.9] | 73.5% [67.0, 79.1] |
| 38 (3.0M) | 99.0% [96.4, 99.7] | 54.0% [47.1, 60.8] | 38.0% [31.6, 44.9] | 90.0% [85.1, 93.4] |

**Graph check run** (2026-11-24, `selfplay_4p_m5pro_graph.json`, 1.65M
decisions, 20 iterations, learning rate decayed over the 1.65M):

| Iteration (decisions) | vs random | vs GreedySettler | vs GreedyTrader | vs oldest snapshot |
|---|---|---|---|---|
| 20 (1.65M) | 77.0% [70.7, 82.3] | 29.5% [23.6, 36.2] | 11.5% [7.8, 16.7] | 71.5% [64.9, 77.3] |

At the same number of decisions the graph network trails the MLP on every
baseline. That's one seed over a short run, so it settles nothing.

**Throughput on the M5 Pro** (measured 2026-11-24):

| | MLP | Graph (64 wide, 3 rounds) |
|---|---|---|
| Collecting, 14 workers | 37.9k decisions/s | 10.1k decisions/s |
| PPO update per 65k-decision iteration, CPU | about 1 s | about 37 s |
| The same on the Apple GPU (`update_device: mps`) | about 0.4 s | 18.7 s in the check run |
| Training including updates | about 27k decisions/s (2026-11-11 run) | about 3.3k decisions/s (2026-11-24 run) |

## What has been done

- **Environment:** a PettingZoo AEC environment with 1,413 observation
  features and 587 actions. It covers trading, sequential discards,
  official dev-card timing and turn-limit truncation. Observations are
  redacted per seat, and the hidden-information tests pass.
- **Training:**
  - self-play PPO written in this repo, with masked logits, per-seat
    trajectories and potential-based VP shaping;
  - equal-size minibatches and a skip for non-finite losses, so a stray
    tiny chunk can no longer turn the weights NaN;
  - `train.log` in each run directory with the console output and any
    traceback;
  - a league of past snapshots and baseline bots;
  - atomic checkpoints and snapshots, and resume;
  - linear learning-rate decay and a KL early stop;
  - evaluation against baselines, fixed reference files and the oldest
    league snapshot;
  - explained variance logging, and `fork` for branching experiments;
  - `fixed_opponents`, which seats one learner against a fixed list of
    opponents (an exploiter run).
- **Policy networks:** `architecture` selects one of two.
  - `"mlp"`: `MlpActorCritic`, two 256-wide layers.
  - `"graph"`: `GraphActorCritic`, message passing over a board graph of 54
    intersections, 72 road slots and 19 hexes. Its neighbor tables live in
    `envs/board_graph.py`, and its per-row heads are mapped back to
    action-table order.
  - Snapshots record their architecture, so either kind loads in a run of
    the other.
  - `update_device` runs PPO updates on the Apple GPU.
- **Configs:**
  - `selfplay_4p_m5pro.json`: MLP, 14 workers, 1B-decision budget.
  - `selfplay_4p_m5pro_graph.json`: the graph network, with updates on MPS.
  - `selfplay_4p.json`: the Mac mini config.
  - `smoke.json`: a seconds-long pipeline check.
- **Cloud:** `scripts/cloud/` holds `push.sh`, `setup.sh`, `start.sh` and
  `pull.sh`, with a README on choosing the machine. `resume --set` changes
  `num_workers` and `update_device` for the new host.
- **Process:** this file, the CLAUDE.md rule that keeps it current, and a
  Stop hook (`.claude/hooks/check_status_log.sh`) that enforces it.

## Assumptions in force

- **The analysed bot is strong, not optimal, and winners are not better
  deciders** (agreed with the user, 2026-12-14). The final MLP beats the
  greedy bots 94% and 91% and no exploiter found a weakness, but it was
  still improving, the graph network matched it at about 6% of its
  training, it almost never opens on a port, and 94% of its trade offers
  fail. In self-play all four seats run the same policy, so winners differ
  from losers mostly by luck (dice, board, seat, card draws), by the
  policy's own sampled choices, and by the positions those led to. So:
  - "what winners did" comparisons (the classic report, winner columns in
    the Lab) describe what fortunate games look like, not what to do;
  - probability changes measured across an action, against the position
    it was made in (event impact, swings, decisive moments, captures,
    robber targets), remove most earlier luck but are still observational
    (the hidden hand drives choices);
  - only the counterfactual playouts in next step 2 give controlled
    answers to "what should I do here";
  - all findings are bot-versus-bot; human opponents trade and err
    differently (next step 3 tests robustness across opponents).

- **Oracle features break hidden information.** `oracle_hands` exists only
  to measure what card counting could be worth. No policy trained with it
  may be reported as a legitimate result or used as a baseline.
- **One board.** The base map's geometry is fixed. The graph tables and the
  action table assume it; only resources, numbers and ports are shuffled
  between games.
- **No memory.** The policy sees the current observation only, with no move
  history or card counting.
- **Messages scaled by width.** Graph messages are neighbor sums divided by
  the table width (3 or 6), not means, so a node touching three tiles gets a
  bigger message than a coastal node touching one.
- **Shared network.** Actor and critic share the network in both
  architectures (no `shared_torso` option yet).
- **MPS is not bit-identical to the CPU.** It matches within 1e-3 after one
  update, as tested. Runs that update on MPS are reproducible only
  approximately.
- **Baselines see the whole game.** The greedy bots get the full game
  object, but no leak was found. A search baseline would have to be
  restricted to the redacted view.

## Open questions

- **Which cloud machine?** Collection runs on CPU workers, so MLP runs need
  cores, not a GPU. Graph runs need both. Cloud throughput is not measured
  yet; `setup.sh` runs `benchmark` on the host.
- **Which network for the medium run?** The MLP trains about 8× faster per
  decision on the M5 Pro: 200M decisions take about 2 hours instead of about
  17. The graph network was meant to need fewer decisions, but at 1.65M it
  was behind. A fair test is a longer graph run (for example 20M decisions,
  about 1.7 hours), compared with the MLP at equal wall-clock time and at
  equal decisions.
- **The learning rate is settled for now.** 4× the current rate did
  clearly worse and 2× was no better (one seed each, 20M decisions). Small
  KL was not the problem. Lowering the rate was not tested. Once a run
  has annealed, raising the rate again loses strength (the exploiter test,
  2026-12-03), so continued training should start low.
- **What is knowing opponents' hands worth?** Still unknown: the 20M-
  decision oracle fork never learned to use the features. Likely causes:
  features added to an already-trained policy with zero weights, little
  training, and a trading setup where blind offers cost nothing because
  seats that cannot pay are declined automatically. A fair test trains an
  oracle run and a control run from scratch with equal budgets, or forks
  for much longer, and checks with the ablation that the features are
  used.
- **Evaluation noise.** 200 games per evaluation gives intervals of about
  ±7 points, which hid the medium run's progress from iteration 100 to
  400. Raising `eval_games` to 1,000 would cost about a minute per
  evaluation.
- **A bigger network?** Not justified yet: model capacity has not been
  shown to be the limit (explained variance is about 0.84), and a bigger
  network slows collection, because each worker runs the policy on CPU one
  decision at a time. Using a GPU for a big network would first need
  batched inference across games.
- **Trading.** Completed trades fell from about 115 to 24 per game while
  offers stayed around 470. It's unclear whether the policy is learning to
  trade well or learning that offers fail.

## Next steps

1. **Resume the graph run** (paused at checkpoint 470, 33.3M decisions;
   command in Status) and, when it reaches 50M, **compare it with the MLP
   at 50M** when
   `runs/graph-50m-20261215-000438` finishes: both greedy bots, the frozen
   MLP (one graph seat against three MLPs, and the reverse), the MLP's
   50M-point numbers from the tables above, and wall-clock time. Report
   the anchor caveat with the result.
2. **Build on the what-if playouts** (built 2026-12-15; see Status). Ideas:
   more positions per game (every turn of the winner, or every opening
   placement including second settlements); turn the opening finding into
   a rule (what the better first settlements had that the chosen ones
   lacked); playouts from user-chosen positions in the explorer; and a
   playout check of the critical-path tables.
3. **Rerun the dynamics with mixed tables** (MLP, graph network and
   baselines together) to see which findings hold against different
   opponents, not only at a table of four copies of one bot.
4. **Refine the Lab with the user.** Replay, dynamics and insights are
   built (see Status). Other ideas: more games (100k+, once the graph run
   is done), a graph-network dataset in the picker, MLP-against-graph
   tables, and deploying to Render as a static site (publish directory
   `dashboard`). Simulations with baseline bots are not reproducible,
   because the baselines draw from unseeded randomness; policy
   simulations are.
5. **Decide whether to extend the MLP.** It was still gaining about 5
   points over itself from about 104M decisions earlier, and no exploiter
   found a weakness. Do **not** extend with `resume --set total_steps=...`:
   that stretches the decay and raises the rate to about 1.4e-4, and the
   exploiter test showed a raised rate loses strength. Fork instead with a
   low rate (for example 5e-5 decaying to 2.5e-5) and judge it against
   `runs/references/mlp-final-500m.pt`.
6. **Optionally, a longer exploiter at a middle rate** (5e-5 to 1e-4, 50M+
   decisions, about 1.5 hours at 10k decisions/s) to make the "no weakness"
   finding firmer.
7. **Clear the Render build command** (user, in the dashboard): the
   site is static files and needs no build.
8. **Graph network speed.** The memory problem is fixed with
   `update_chunk_size` (see Status). The update still takes about 13 s of
   each 21 to 23 s iteration; nearly all of it is the network's forward and
   backward passes (Adam, clipping and data movement are under 2 s).
   Rejected so far, since neither helps enough: a rows-first tensor layout
   (no faster on the GPU) and bfloat16 autocast (about 9% faster). Options
   left: `graph_width` 32 (a different model), overlapping collection with
   the update (slightly off-policy), and batched inference across games per
   worker for collection (10.1k decisions/s against the MLP's 37.9k).
9. **Re-test the oracle, then decide on memory** (saved for later by the
   user, 2026-12-03). The first oracle test was inconclusive (see Open
   questions). Plan:
   - Train an oracle run (`oracle_hands=true`) and a control run from
     scratch, side by side with equal budgets (about 50M decisions each),
     so the network grows up with the features.
   - Before comparing win rates, check that the oracle run uses the
     features with the ablation: at each decision with more than one legal
     action, compare the policy's action distribution on the true
     observation against copies with the oracle block zeroed and with the
     opponents' blocks rotated, and report KL and how often the top action
     changes, by decision kind. Zeroing the seat's own resource counts gives
     the scale (9.9% of top actions changed in the first test).
   - Promote the ablation into `analytics/` with tests first. A prototype
     exists only in the session scratchpad
     (`/private/tmp/claude-501/s/946885221035/scratchpad/oracle_ablation.py`),
     which was cleared by 2026-12-09, so rebuild it from the description
     above.
   - If the oracle run uses the hands and wins clearly more, build card
     counting from public events; if it uses them and does not, drop it.
10. **More logging.** A `shared_torso` experiment.
11. **Stronger baselines.** A value-function bot and depth-2 search,
   restricted to the redacted view.
12. **Clean up `main.py`.** It is still a stub that prints a greeting.

The cloud host is on hold by the user's choice; `scripts/cloud/` is ready
when needed.
