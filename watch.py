"""Watch the trained model play the Dealer (simulated), narrated turn by turn.

  python watch.py                       # watch 1 game: trained model vs Dealer
  python watch.py --games 3 --seed 10
  python watch.py --reveal              # also show the true (hidden) shell order
  python watch.py --model ""            # no model -> watch the HeuristicDealer self-play

Use this to verify the model behaves sensibly BEFORE wiring up real-game perception.
The same `render_state` HUD is reused as the on-screen debug overlay later (spec §8).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from buckshot import GameConfig, HeuristicDealer  # noqa: E402
from buckshot.render import watch_game  # noqa: E402


def load_agent(model_path: str):
    if not model_path:
        print("(no --model given; using HeuristicDealer as the 'agent')\n")
        return HeuristicDealer()
    from sb3_contrib import MaskablePPO
    from buckshot.agents import ModelPolicy
    return ModelPolicy(MaskablePPO.load(model_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/maskppo_dealer")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reveal", action="store_true", help="show the hidden shell order")
    args = ap.parse_args()

    agent = load_agent(args.model)
    dealer = HeuristicDealer()
    wins = [0, 0]
    for g in range(args.games):
        print("\n" + "#" * 50 + f"  GAME {g + 1}/{args.games}  (seed {args.seed + g})  " + "#" * 5)
        w = watch_game(agent, dealer, seed=args.seed + g, config=GameConfig(), reveal=args.reveal)
        wins[w] += 1
    if args.games > 1:
        print(f"\n=== AGENT {wins[0]} / DEALER {wins[1]} over {args.games} games ===")


if __name__ == "__main__":
    main()
