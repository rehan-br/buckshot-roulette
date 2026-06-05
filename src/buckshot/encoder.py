"""Fixed-length observation encoding (spec §4) — the contract the policy and the
perception layer both conform to (spec §12).

`encode_observation(state)` returns a flat float32 vector from the CURRENT player's
perspective ("my" vs "opp" swap with `current_player`), built only from public
info + that player's `Knowledge`. The layout is identical whether or not items are
present (zeros when absent), so one model handles every mode.
"""
from __future__ import annotations

import numpy as np

from .state import GameState
from .types import NUM_ACTIONS, NUM_ITEMS, ShellType, other

K_FUTURE = 8          # buffer size for Burner-Phone facts (max non-current shells is 7)
_OFFSET_NORM = 8.0    # normalize shell offsets by the max load size

# Vector layout (see OBS_FIELDS for the running index map):
#   p_live(1) counts(3) charges(3) my_items(9) opp_items(9) flags(3) current(2) future(K*3)
OBS_DIM = 1 + 3 + 3 + NUM_ITEMS + NUM_ITEMS + 3 + 2 + K_FUTURE * 3  # = 54

OBS_FIELDS: list[str] = (
    ["p_live", "live_remaining", "blank_remaining", "total_remaining",
     "my_charges", "opp_charges", "max_charges"]
    + [f"my_item_{i}" for i in range(NUM_ITEMS)]
    + [f"opp_item_{i}" for i in range(NUM_ITEMS)]
    + ["saw_active", "i_am_cuffed", "opp_cuffed",
       "current_known_live", "current_known_blank"]
    + [f"future_{i}_{s}" for i in range(K_FUTURE) for s in ("present", "offset", "is_live")]
)
assert len(OBS_FIELDS) == OBS_DIM


def current_known_shell(state: GameState, player: int) -> ShellType | None:
    """Thin alias for `state.known_current` — kept for the encoder/policy import path."""
    return state.known_current(player)


def encode_observation(state: GameState, player: int | None = None) -> np.ndarray:
    """Encode from `player`'s perspective (defaults to the current player). The env
    passes a fixed agent id so the agent always sees a consistent 'me vs opp' frame,
    even on a terminal state reached during the opponent's turn."""
    p = state.current_player if player is None else player
    opp = other(p)
    v = np.zeros(OBS_DIM, dtype=np.float32)
    i = 0

    v[i] = state.p_live(); i += 1
    v[i] = state.live_remaining; i += 1
    v[i] = state.blank_remaining; i += 1
    v[i] = state.total_remaining; i += 1

    v[i] = state.charges[p]; i += 1
    v[i] = state.charges[opp]; i += 1
    v[i] = state.max_charges; i += 1

    for c in state.items[p]:
        v[i] = c; i += 1
    for c in state.items[opp]:
        v[i] = c; i += 1

    v[i] = float(state.saw_active); i += 1
    v[i] = float(state.cuffed[p]); i += 1
    v[i] = float(state.cuffed[opp]); i += 1

    cur = current_known_shell(state, p)
    v[i] = float(cur == ShellType.LIVE); i += 1
    v[i] = float(cur == ShellType.BLANK); i += 1

    # Known future shells (Burner Phone), nearest first.
    future = sorted(state.knowledge[p].future.items())[:K_FUTURE]
    for offset, shell in future:
        v[i] = 1.0                              # present
        v[i + 1] = offset / _OFFSET_NORM        # normalized offset
        v[i + 2] = float(shell == ShellType.LIVE)
        i += 3
    # remaining future slots stay zero
    return v


def encode_observation_dict(state: GameState, player: int | None = None) -> dict:
    """Human-readable view of the same data — for the debug HUD (spec §8)."""
    vec = encode_observation(state, player)
    return {name: float(val) for name, val in zip(OBS_FIELDS, vec)}
