"""Train a MaskablePPO policy on BuckshotEnv (spec §7, milestone 4).

Examples
--------
  python train.py                          # ~600k steps vs the Dealer, save to models/
  python train.py --timesteps 2000000 --n-envs 12
  python train.py --shaping 0.05           # small damage shaping (anneals to 0)

The agent learns vs the code-faithful HeuristicDealer (our true target, spec §6).
Run eval.py afterwards to benchmark win-rate vs the Dealer / baselines / the solver.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from buckshot.config import GameConfig  # noqa: E402
from buckshot.dealer import HeuristicDealer  # noqa: E402
from buckshot.env import BuckshotEnv  # noqa: E402


def make_env(shaping: float, randomize_start: bool, rank: int):
    def _init():
        env = BuckshotEnv(
            opponent=HeuristicDealer(),
            config=GameConfig(),
            reward_shaping=shaping,
            randomize_start=randomize_start,
            seed=1000 + rank,
        )
        return Monitor(env)

    return _init


class _AnnealShaping:
    """Linearly anneal each env's reward_shaping to 0 over training (spec §7)."""

    def __init__(self, vec_env, start: float, total: int):
        self.vec, self.start, self.total = vec_env, start, total

    def __call__(self, locals_, globals_):
        frac = min(1.0, locals_["self"].num_timesteps / self.total)
        self.vec.env_method("__setattr__", "reward_shaping", self.start * (1.0 - frac))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--shaping", type=float, default=0.0, help="initial damage shaping (annealed to 0)")
    ap.add_argument("--randomize-start", action="store_true")
    ap.add_argument("--out", type=str, default="models/maskppo_dealer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subproc", action="store_true",
                    help="use SubprocVecEnv (rarely worth it; the env is microsecond-cheap)")
    args = ap.parse_args()

    fns = [make_env(args.shaping, args.randomize_start, i) for i in range(args.n_envs)]
    vec = SubprocVecEnv(fns) if args.subproc else DummyVecEnv(fns)
    model = MaskablePPO(
        "MlpPolicy",
        vec,
        seed=args.seed,
        n_steps=512,
        batch_size=512,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        learning_rate=3e-4,
        n_epochs=10,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
    )
    cb = _AnnealShaping(vec, args.shaping, args.timesteps) if args.shaping > 0 else None
    model.learn(total_timesteps=args.timesteps, callback=cb, progress_bar=False)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print(f"saved model to {args.out}.zip")
    vec.close()


if __name__ == "__main__":
    main()
