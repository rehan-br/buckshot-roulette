"""Adapters that present a trained model as a `Policy`, so the simulator's
`play_game`/`play_match` harness can benchmark it against the Dealer, baselines, and
the exact solver (spec §7).

`ModelPolicy` wraps any sb3-contrib MaskablePPO model (or anything with a compatible
`.predict(obs, action_masks=..., deterministic=...)`). It carries no heavy dependency
itself — it just feeds the model the same observation + mask the env produces, from the
perspective of whichever seat it is controlling.
"""
from __future__ import annotations

import numpy as np

from . import engine as E
from .dealer import Policy
from .encoder import encode_observation
from .state import GameState


class ModelPolicy(Policy):
    def __init__(self, model, deterministic: bool = True):
        self.model = model
        self.deterministic = deterministic

    def choose_action(self, state: GameState) -> int:
        player = state.current_player
        obs = encode_observation(state, player)
        mask = np.array(E.legal_actions(state), dtype=bool)
        action, _ = self.model.predict(
            obs, action_masks=mask, deterministic=self.deterministic
        )
        return int(action)
