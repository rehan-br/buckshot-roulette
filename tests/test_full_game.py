"""Integration — full games run to a valid terminal state across many seeds,
including the all-9-items mode (spec §0, §7, §10)."""
from buckshot import (
    GameConfig,
    GreedyPolicy,
    HeuristicDealer,
    RandomPolicy,
    play_game,
)


def test_random_games_always_terminate_with_a_winner():
    for seed in range(300):
        res = play_game((RandomPolicy(), RandomPolicy()), seed=seed)
        assert res.winner in (0, 1)
        assert res.steps > 0


def test_dealer_vs_greedy_runs_to_completion():
    for seed in range(100):
        res = play_game((HeuristicDealer(), GreedyPolicy()), seed=seed)
        assert res.winner in (0, 1)


def test_item_heavy_mode_runs():
    # Force lots of items so every item type gets exercised across many games.
    cfg = GameConfig(items_per_set_min=5, items_per_set_max=8, charge_min=3, charge_max=4)
    for seed in range(100):
        res = play_game((HeuristicDealer(), HeuristicDealer()), config=cfg, seed=seed)
        assert res.winner in (0, 1)


def test_no_items_mode_runs():
    cfg = GameConfig(enable_items=False)
    for seed in range(100):
        res = play_game((HeuristicDealer(), GreedyPolicy()), config=cfg, seed=seed)
        assert res.winner in (0, 1)
