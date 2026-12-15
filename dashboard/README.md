# Strategy dashboard

A static site that shows what a trained policy does when it wins.

## Pages

- `index.html` (Catan Lab): a dark, map-first view with two modes.
  - **Replay** (default): step through a real simulated game. The board
    shows the pieces after the chosen event, a chart under it shows every
    player's win probability after every event (the decisive moment and
    the biggest swings marked), and the inspector explains the moment:
    each player's chances and their change, the critical path for the
    player to move (what players in a similar position built next and how
    it went), the winner's path from there, and the game's biggest swings.
    ← and → step through events (Shift for whole turns). At analysed key
    moments (marked with triangles under the chart) a "What if" panel
    compares the moves the bot considered: each was played out to the end
    many times from the identical position with the same dice, giving its
    win rate and its paired difference from the move actually played.
    Hovering a move shows it on the board.
  - **Board explorer**: clicking a tile, number token, intersection, port
    or resource opens its statistics across every simulated game.
    Overlays colour each intersection by pips, the bot's pick rate or the
    win rate of spots like it, or each tile by robber pressure.
  - An insights strip lists findings about how games are won; each opens
    the charts behind it in the inspector, including how far to trust the
    win probabilities.
- `classic.html`: the first, light report with every chart and its table.

Boards are shuffled every game, so the map's statistics are grouped by
kind (ore on 8, any 11-pip spot), not by position. See
`catan_bots.analytics.board_insights`.

Win probabilities come from the evaluating policy's value head, asked from
every seat after every event (`catan_bots.analytics.timeline`) and
calibrated on the games' outcomes (`catan_bots.analytics.dynamics`). They
need a simulation run with `--evaluator`, and the what-if panel needs
playouts from it:

```bash
uv run python -m catan_bots.analytics simulate data/simulations/mlp-final-timeline \
    --seats runs/references/mlp-final-500m.pt --games 10000 --workers 4 \
    --evaluator runs/references/mlp-final-500m.pt

# Play out the top moves at key moments of the 24 sample games
# (about 40 minutes on 16 cores), then attach them to the dataset.
uv run python -m catan_bots.analytics whatif data/simulations/mlp-final-timeline \
    --policy runs/references/mlp-final-500m.pt --output data/whatif/mlp-final \
    --playouts 200 --top 4 --workers 16
uv run python -m catan_bots.analytics insights data/simulations/mlp-final-timeline \
    --whatif data/whatif/mlp-final --name mlp-final --title "MLP · 500M decisions"
```

## How it is built

The site is plain HTML, CSS and JavaScript with hand-drawn SVG charts; it
has no build step. Each dataset is one JSON file in `data/`, listed in
`data/datasets.json`, and the "Model" picker switches between them.

The data comes from simulated games:

```bash
# 1. Record games with a policy (or baseline bot) in every seat.
uv run python -m catan_bots.analytics simulate data/simulations/mlp-final \
    --seats runs/references/mlp-final-500m.pt --games 20000 --workers 4

# 2. Summarise them into data/mlp-final.json and list it.
uv run python -m catan_bots.analytics insights data/simulations/mlp-final \
    --name mlp-final --title "MLP, 500M decisions"

# 3. Look at it on http://localhost:8000.
uv run python -m catan_bots.analytics serve
```

`simulate` skips chunks it has already written, so rerunning it with a
larger `--games` adds games to the same directory.

## Colours

The Lab's chart colours were checked on its chart surface `#111722`
against the dark lightness band: the ember accent `#f6602f` (selection,
winners, single series) and the slate `#5b6578` (everything else) are 15.3
apart under simulated colour blindness and 27.7 in normal vision. The
win-rate overlay diverges from steel `#5b8cff` below 25% through a grey
midpoint to ember above it. Resource colours are decoration paired with an
icon and a name on every tile, chip and port.

The classic report's chart colours were checked with the data-viz palette validator against the
card surface `#fffdf7`: the brick accent `#a63d1f` (winners, single series)
and the taupe `#8a8373` (everyone else) are 18.6 apart under simulated
colour blindness and 22 apart in normal vision. The resource colours on the
board drawings fail that check (wood and brick, sheep and wheat look alike
to colour-blind readers), so every tile and chip also carries its name.

## Deploying

Any static host works, since the site is just files. On Render, create a
static site with the publish directory `dashboard` and no build command.
