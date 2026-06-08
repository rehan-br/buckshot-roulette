"""Command-line front end for the exact no-item solver (`buckshot.solver`).

Ask for the optimal SELF/OPP move and the acting player's expected score in any
belief state — the public counts (charges per player, live/blank in the load) with
the firing order hidden. Two horizons mirror `EndgameSolver`:

- default: the **single-load** endgame (leaf = draw when the load empties with both
  alive). The verified correctness oracle (spec §7).
- ``--full``: the **reload-aware** full game (a load-empty leaf racks a fresh load),
  i.e. the true no-item optimal. Needs the load distribution, so it is solved against
  the default :class:`~buckshot.config.GameConfig` (override shell bounds with
  ``--shells-min`` / ``--shells-max`` / ``--unbalanced``).

Run as ``python -m buckshot.solve --c0 2 --c1 2 --live 3 --blank 2``.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import GameConfig
from .solver import OPP, SELF, EndgameSolver
from .types import Action


def _action_name(action: int) -> str:
    """SELF/OPP code -> the engine's canonical action name."""
    return Action(action).name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="buckshot.solve",
        description="Exact optimal move + win probability for a no-item Buckshot belief state.",
    )
    p.add_argument("--c0", type=int, required=True, help="player 0's remaining charges (>0)")
    p.add_argument("--c1", type=int, required=True, help="player 1's remaining charges (>0)")
    p.add_argument("--live", type=int, required=True, help="live shells left in the load (>=0)")
    p.add_argument("--blank", type=int, required=True, help="blank shells left in the load (>=0)")
    p.add_argument(
        "--cur", type=int, choices=(0, 1), default=0,
        help="which player is about to act (default: 0)",
    )
    p.add_argument(
        "--full", action="store_true",
        help="use the reload-aware full-game solver instead of the single-load endgame",
    )
    p.add_argument("--draw", type=float, default=0.5, help="value of a drawn load (default: 0.5)")
    p.add_argument("--shells-min", type=int, help="(--full) min shells per load; default from GameConfig")
    p.add_argument("--shells-max", type=int, help="(--full) max shells per load; default from GameConfig")
    p.add_argument(
        "--unbalanced", action="store_true",
        help="(--full) use the uniform live split instead of the balanced one",
    )
    return p


def _validate(args: argparse.Namespace) -> str | None:
    """Return an error message for an impossible state, or None if the state is sane."""
    if args.c0 <= 0 or args.c1 <= 0:
        return "both players must start with > 0 charges (a player at 0 has already lost)"
    if args.live < 0 or args.blank < 0:
        return "live and blank counts cannot be negative"
    if args.live + args.blank == 0:
        return "the load is empty (live + blank == 0): there is no move to make"
    if not args.full and args.live + args.blank > 0:
        # A single-load query with more shells than charges-to-deal is fine; nothing to check.
        pass
    return None


def solve(args: argparse.Namespace) -> tuple[int, float]:
    """Return ``(optimal_action, value)`` for the requested state.

    ``value`` is always player 0's expected score; the optimal action is for ``cur``.
    """
    if args.full:
        config = GameConfig()
        overrides = {}
        if args.shells_min is not None:
            overrides["shells_min"] = args.shells_min
        if args.shells_max is not None:
            overrides["shells_max"] = args.shells_max
        if args.unbalanced:
            overrides["balanced_shells"] = False
        if overrides:
            config = replace(config, **overrides)
        solver = EndgameSolver(draw=args.draw, config=config)
        action = solver.full_optimal_action(args.c0, args.c1, args.live, args.blank, args.cur)
        value = solver.full_value(args.c0, args.c1, args.live, args.blank, args.cur)
    else:
        solver = EndgameSolver(draw=args.draw)
        action = solver.optimal_action(args.c0, args.c1, args.live, args.blank, args.cur)
        value = solver.minimax_value(args.c0, args.c1, args.live, args.blank, args.cur)
    return action, value


def format_result(args: argparse.Namespace, action: int, value: float) -> str:
    """Human-readable summary: the move for `cur` and each player's win probability."""
    horizon = "full game (reload-aware)" if args.full else "single-load endgame"
    p0 = value
    p1 = 1.0 - value
    cur_win = p0 if args.cur == 0 else p1
    target = "the opponent" if action == OPP else "themselves"
    return (
        f"State: charges {args.c0} vs {args.c1}, load {args.live}L/{args.blank}B, "
        f"player {args.cur} to act [{horizon}]\n"
        f"Optimal move: {_action_name(action)} (shoot {target})\n"
        f"Player {args.cur} win probability: {cur_win:.4f}\n"
        f"Expected score  P0={p0:.4f}  P1={p1:.4f}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    err = _validate(args)
    if err is not None:
        print(f"error: {err}", file=sys.stderr)
        return 2
    action, value = solve(args)
    print(format_result(args, action, value))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
