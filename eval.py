"""Benchmark a trained MaskablePPO policy (spec §7).

  python eval.py                              # eval models/maskppo_dealer.zip
  python eval.py --model models/foo --games 20000

Reports win-rate vs the code-faithful Dealer (our target), the baselines, and — on a
no-item config — vs the exact full-game optimal, to measure the optimality gap.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from sb3_contrib import MaskablePPO  # noqa: E402

from buckshot import (  # noqa: E402
    EndgameSolver,
    GameConfig,
    GreedyPolicy,
    HeuristicDealer,
    OptimalFullPolicy,
    RandomPolicy,
    play_match,
)
from buckshot.agents import ModelPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/maskppo_dealer")
    ap.add_argument("--games", type=int, default=10_000)
    args = ap.parse_args()

    model = MaskablePPO.load(args.model)
    agent = ModelPolicy(model, deterministic=True)

    print(f"== {args.model} over {args.games} games each ==")
    for name, opp, seed in [
        ("Dealer", HeuristicDealer(), 1),
        ("Greedy", GreedyPolicy(), 2),
        ("Random", RandomPolicy(), 3),
    ]:
        res = play_match((agent, opp), games=args.games, seed=seed)
        print(f"  vs {name:7s}: {res.p0_winrate:.1%}")

    # Optimality gap on a no-item config (the solver is exact there). With the single-
    # player turn-reset, optimal-vs-optimal is NOT 0.5 — it's the game value G (seat-0
    # edge), so we compare the model to G, both with the agent moving first.
    cfg = GameConfig(enable_items=False)
    solver = EndgameSolver(config=cfg)
    n_mc = cfg.charge_max - cfg.charge_min + 1
    G = sum(solver.full_initial_value(mc, 0) for mc in range(cfg.charge_min, cfg.charge_max + 1)) / n_mc
    res = play_match((agent, OptimalFullPolicy(solver)), games=args.games, seed=4,
                     config=cfg, alternate_first=False)
    gap = G - res.p0_winrate
    print(f"  vs Optimal (no-items): {res.p0_winrate:.1%}  "
          f"(exact ceiling G={G:.1%}; gap {gap:+.1%} = {res.p0_winrate / G:.0%} of optimal)")


if __name__ == "__main__":
    main()
