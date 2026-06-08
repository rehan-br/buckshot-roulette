"""Spec §7 — RL plumbing: the env trains under MaskablePPO and the model adapter
produces legal actions that integrate with the simulator harness.

Skipped automatically if the RL stack (sb3-contrib/torch) isn't installed, so the
core suite stays runnable without the heavy deps.
"""
import numpy as np
import pytest

pytest.importorskip("sb3_contrib")
from sb3_contrib import MaskablePPO  # noqa: E402

from buckshot import HeuristicDealer, legal_actions, new_round, play_game  # noqa: E402
from buckshot.agents import ModelPolicy  # noqa: E402
from buckshot.env import BuckshotEnv  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model():
    env = BuckshotEnv(seed=0)
    model = MaskablePPO("MlpPolicy", env, n_steps=128, batch_size=64, seed=0, verbose=0)
    model.learn(total_timesteps=256)  # just enough to exercise the masked pipeline
    return model


def test_maskable_ppo_trains_on_the_env(tiny_model):
    # If learn() returned, masked rollout collection + updates worked end to end.
    assert tiny_model is not None


def test_model_policy_only_picks_legal_actions(tiny_model):
    policy = ModelPolicy(tiny_model)
    for seed in range(30):
        state = new_round(seed=seed)
        action = policy.choose_action(state)
        assert legal_actions(state)[action], f"model picked illegal action {action}"


def test_model_policy_plays_a_full_game(tiny_model):
    policy = ModelPolicy(tiny_model)
    res = play_game((policy, HeuristicDealer()), seed=0)
    assert res.winner in (0, 1)


def test_predict_respects_mask_directly(tiny_model):
    # A pinned mask must force the chosen action into the legal set.
    obs = np.zeros(BuckshotEnv().observation_space.shape, dtype=np.float32)
    mask = np.zeros(11, dtype=bool)
    mask[1] = True  # only SHOOT_OPPONENT legal
    action, _ = tiny_model.predict(obs, action_masks=mask, deterministic=True)
    assert int(action) == 1
