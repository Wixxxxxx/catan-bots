"""Command line for simulations, dashboard data and the local dashboard server.

Examples::

    # Record 20,000 games of the final MLP in every seat.
    uv run python -m catan_bots.analytics simulate data/simulations/mlp-final \\
        --seats runs/references/mlp-final-500m.pt --games 20000 --workers 4

    # Summarise them for the dashboard as the dataset "mlp-final".
    uv run python -m catan_bots.analytics insights data/simulations/mlp-final \\
        --name mlp-final --title "MLP, 500M decisions"

    # Serve the dashboard on http://localhost:8000.
    uv run python -m catan_bots.analytics serve
"""

import argparse
import functools
import http.server
from pathlib import Path

from catan_bots.analytics.insights import InsightBuilder, write_dataset
from catan_bots.analytics.simulation import SimulationConfig, simulate
from catan_bots.analytics.whatif import WhatIfConfig
from catan_bots.analytics.whatif import run as run_whatif

DASHBOARD = Path("dashboard")


def command_simulate(args: argparse.Namespace) -> int:
    """Play and record games.

    Args:
        args: Parsed arguments.

    Returns:
        Exit status.
    """
    config = SimulationConfig(
        seats=tuple(args.seats),
        games=args.games,
        workers=args.workers,
        chunk_size=args.chunk_size,
        seed=args.seed,
        deterministic=args.deterministic,
        evaluator=args.evaluator or "",
    )
    played = simulate(config, args.output)
    print(f"played {played} games into {args.output}", flush=True)
    return 0


def command_insights(args: argparse.Namespace) -> int:
    """Summarise a simulation into a dashboard dataset.

    Args:
        args: Parsed arguments.

    Returns:
        Exit status.
    """
    insights = InsightBuilder.from_directory(args.simulation, args.whatif).build(
        title=args.title or args.name
    )
    path = write_dataset(args.dashboard / "data", args.name, insights)
    print(f"wrote {path} ({insights['meta']['games']:,} games)", flush=True)
    return 0


def command_whatif(args: argparse.Namespace) -> int:
    """Play out candidate moves at key moments of a simulation's sample games.

    Args:
        args: Parsed arguments.

    Returns:
        Exit status.
    """
    builder = InsightBuilder.from_directory(args.simulation)
    replays = builder.dynamics().replays(builder.sample_game_ids()[: args.games])
    seeds = dict(builder.games.select("game", "seed").iter_rows())
    config = WhatIfConfig(
        policy=args.policy,
        playouts=args.playouts,
        top=args.top,
        swings=args.swings,
        workers=args.workers,
    )
    frame = run_whatif(config, replays, seeds, args.output)
    print(f"played out {frame.height} candidates into {args.output}", flush=True)
    return 0


def command_serve(args: argparse.Namespace) -> int:
    """Serve the dashboard directory over HTTP until interrupted.

    Args:
        args: Parsed arguments.

    Returns:
        Exit status.
    """
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(args.dashboard)
    )
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"dashboard at http://localhost:{args.port}", flush=True)
        server.serve_forever()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Define the command line.

    Returns:
        The argument parser.
    """
    parser = argparse.ArgumentParser(prog="python -m catan_bots.analytics")
    commands = parser.add_subparsers(dest="command", required=True)

    sim = commands.add_parser("simulate", help="play and record games")
    sim.add_argument("output", type=Path, help="directory for the tables")
    sim.add_argument(
        "--seats",
        nargs="+",
        required=True,
        help="policy files or baseline names: one for every seat, or four",
    )
    sim.add_argument("--games", type=int, required=True)
    sim.add_argument("--workers", type=int, default=4)
    sim.add_argument("--chunk-size", type=int, default=500)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--deterministic", action="store_true")
    sim.add_argument(
        "--evaluator",
        help="policy file whose value head scores every seat (timeline tables)",
    )
    sim.set_defaults(handler=command_simulate)

    ins = commands.add_parser("insights", help="summarise a simulation")
    ins.add_argument("simulation", type=Path)
    ins.add_argument("--name", required=True, help="dataset id (file name)")
    ins.add_argument("--title", help="dataset name shown in the dashboard")
    ins.add_argument("--dashboard", type=Path, default=DASHBOARD)
    ins.add_argument("--whatif", type=Path, help="what-if results to attach")
    ins.set_defaults(handler=command_insights)

    wi = commands.add_parser("whatif", help="play out candidate moves at key moments")
    wi.add_argument(
        "simulation", type=Path, help="simulation recorded with --evaluator"
    )
    wi.add_argument("--policy", required=True, help="the policy that played it")
    wi.add_argument("--output", type=Path, required=True)
    wi.add_argument("--games", type=int, default=24, help="sample games to analyse")
    wi.add_argument("--playouts", type=int, default=200)
    wi.add_argument("--top", type=int, default=4)
    wi.add_argument("--swings", type=int, default=5)
    wi.add_argument("--workers", type=int, default=8)
    wi.set_defaults(handler=command_whatif)

    serve = commands.add_parser("serve", help="serve the dashboard locally")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--dashboard", type=Path, default=DASHBOARD)
    serve.set_defaults(handler=command_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments, or `None` for `sys.argv`.

    Returns:
        Exit status.
    """
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
