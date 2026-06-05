"""Spec §5/§7 — the Gymnasium environment: contract, masking, rewards, determinism."""
import random

import numpy as np

from buckshot import NUM_ACTIONS, OBS_DIM, Action, GameConfig, HeuristicDealer
from buckshot.engine import IllegalActionError
from buckshot.env import BuckshotEnv


def _masked_random_action(env, rng):
    legal = np.flatnonzero(env.action_masks())
    return int(rng.choice(legal))


def _first_legal_action(env):
    return int(np.flatnonzero(env.action_masks())[0])


def test_reset_contract():
    env = BuckshotEnv(seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert "action_mask" in info
    assert info["action_mask"].shape == (NUM_ACTIONS,) and info["action_mask"].dtype == bool
    assert info["action_mask"].any()  # at least the shots are legal


def test_action_mask_matches_engine():
    env = BuckshotEnv(seed=1)
    env.reset(seed=1)
    from buckshot.engine import legal_actions
    assert list(env.action_masks()) == legal_actions(env.state)
    # Agent moves first by default.
    assert env.state.current_player == env.agent_id


def test_masked_action_is_rejected():
    env = BuckshotEnv(config=GameConfig(enable_items=False), seed=2)
    env.reset(seed=2)
    # With no items, any USE_* action is illegal.
    try:
        env.step(Action.USE_CIGARETTES)
        assert False, "expected IllegalActionError"
    except IllegalActionError:
        pass


def test_step_contract_and_episode_terminates_with_pm1():
    env = BuckshotEnv(seed=3)
    for ep in range(200):
        obs, info = env.reset(seed=ep)
        rng = random.Random(1000 + ep)
        total = 0.0
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            a = _masked_random_action(env, rng)
            obs, reward, terminated, truncated, info = env.step(a)
            assert obs.shape == (OBS_DIM,)
            assert env.observation_space.contains(obs)
            total += reward
            steps += 1
            assert steps < 5000
        assert not truncated, "episode should terminate, not truncate"
        # With no shaping, reward is purely terminal +-1.
        assert total in (1.0, -1.0)


def test_no_shaping_means_zero_intermediate_reward():
    env = BuckshotEnv(reward_shaping=0.0, seed=4)
    env.reset(seed=4)
    rng = random.Random(99)
    rewards = []
    terminated = truncated = False
    while not (terminated or truncated):
        _, r, terminated, truncated, _ = env.step(_masked_random_action(env, rng))
        rewards.append(r)
    assert all(r == 0.0 for r in rewards[:-1])
    assert rewards[-1] in (1.0, -1.0)


def test_shaping_produces_intermediate_signal():
    # Over an episode, dealing/taking damage must surface as nonzero intermediate reward.
    seen_nonzero = False
    for ep in range(50):
        env = BuckshotEnv(reward_shaping=1.0, seed=ep)
        env.reset(seed=ep)
        rng = random.Random(7 + ep)
        terminated = truncated = False
        rewards = []
        while not (terminated or truncated):
            _, r, terminated, truncated, _ = env.step(_masked_random_action(env, rng))
            rewards.append(r)
        if any(r not in (1.0, -1.0, 0.0) for r in rewards) or any(
            abs(r) not in (0.0, 1.0) and r != 0.0 for r in rewards[:-1]
        ):
            seen_nonzero = True
            break
    assert seen_nonzero


def test_determinism_same_seed_same_trajectory():
    def run():
        env = BuckshotEnv(seed=123)
        env.reset(seed=123)
        rewards = []
        terminated = truncated = False
        while not (terminated or truncated):
            _, r, terminated, truncated, _ = env.step(_first_legal_action(env))
            rewards.append(r)
        return rewards

    assert run() == run()


def test_control_returns_only_on_agent_turn():
    env = BuckshotEnv(seed=5)
    env.reset(seed=5)
    rng = random.Random(5)
    terminated = truncated = False
    while not (terminated or truncated):
        # Whenever the env hands us control, it must be the agent's decision with a real mask.
        assert env.state.current_player == env.agent_id
        assert env.action_masks().any()
        _, _, terminated, truncated, _ = env.step(_masked_random_action(env, rng))
