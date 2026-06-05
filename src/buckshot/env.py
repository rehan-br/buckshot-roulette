"""Gymnasium environment wrapping the engine for single-agent RL (spec §5, §7).

The learning agent is one player (default player 0); the other is a fixed
`OpponentPolicy` whose turns are auto-played inside `step`/`reset`, so the agent only
ever sees its own decision points. Observations come from the encoder (spec §4) and a
legal-action mask is exposed via `action_masks()` for sb3-contrib MaskablePPO.

Reward: terminal +1 win / −1 loss, plus optional annealed shaping
`reward_shaping·(damage_dealt − damage_taken)` to speed early learning (spec §7); set
`reward_shaping=0` for the pure objective.
"""
from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import engine as E
from .config import GameConfig
from .dealer import HeuristicDealer, Policy
from .encoder import OBS_DIM, encode_observation
from .types import NUM_ACTIONS, other

_OBS_HIGH = 16.0  # generous upper bound for counts/charges/items; p_live/flags/offsets <= 1


class BuckshotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        opponent: Policy | None = None,
        config: GameConfig | None = None,
        reward_shaping: float = 0.0,
        agent_id: int = 0,
        randomize_start: bool = False,
        seed: int | None = None,
        max_steps: int = 5000,
    ):
        super().__init__()
        self.opponent = opponent or HeuristicDealer()
        self.config = config or GameConfig()
        self.reward_shaping = reward_shaping
        self.agent_id = agent_id
        self.randomize_start = randomize_start
        self.max_steps = max_steps

        self.observation_space = spaces.Box(
            low=0.0, high=_OBS_HIGH, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self._rng = random.Random(seed)
        self.state = None
        self._done = True
        self._steps = 0

    # ------------------------------------------------------------------ #
    @property
    def _opp(self) -> int:
        return other(self.agent_id)

    def action_masks(self) -> np.ndarray:
        """Legal-action mask for the agent's current decision (MaskablePPO hook)."""
        if self._done or self.state is None or self.state.current_player != self.agent_id:
            return np.zeros(NUM_ACTIONS, dtype=bool)
        return np.array(E.legal_actions(self.state), dtype=bool)

    def _obs(self) -> np.ndarray:
        return encode_observation(self.state, self.agent_id)

    def _info(self) -> dict:
        return {"action_mask": self.action_masks()}

    def _autoplay_opponent(self) -> None:
        """Run the opponent's (and any skipped/cuffed) turns until it's the agent's
        decision again or the round ends."""
        while (
            self.state.winner is None
            and self.state.current_player != self.agent_id
            and self._steps < self.max_steps
        ):
            action = self.opponent.choose_action(self.state)
            E.step(self.state, action)
            self._steps += 1

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        first = (
            self._rng.randint(0, 1) if self.randomize_start else self.agent_id
        )
        self.state = E.new_round(config=self.config, rng=self._rng, first_player=first)
        self._done = False
        self._steps = 0
        self._autoplay_opponent()  # in case the opponent starts
        if self.state.winner is not None:  # extremely unlikely, but stay well-defined
            self._done = True
        return self._obs(), self._info()

    def step(self, action: int):
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        if self.state.current_player != self.agent_id:
            raise RuntimeError("internal: stepped on the opponent's turn")
        if not E.legal_actions(self.state)[action]:
            raise E.IllegalActionError(f"masked action {action} attempted")

        before_me, before_opp = self.state.charges[self.agent_id], self.state.charges[self._opp]
        E.step(self.state, action)
        if self.state.winner is None:
            self._autoplay_opponent()
        self._steps += 1
        after_me, after_opp = self.state.charges[self.agent_id], self.state.charges[self._opp]

        dealt = max(0, before_opp - after_opp)
        taken = max(0, before_me - after_me)
        reward = self.reward_shaping * (dealt - taken)

        terminated = self.state.winner is not None
        truncated = False
        if terminated:
            reward += 1.0 if self.state.winner == self.agent_id else -1.0
            self._done = True
        elif self._steps >= self.max_steps:
            truncated = True
            self._done = True

        return self._obs(), float(reward), terminated, truncated, self._info()
