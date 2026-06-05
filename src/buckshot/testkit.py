"""Helpers for building fully-controlled states in tests and debugging.

These bypass random loading so a test can pin the exact chamber order, charges, and
inventories — essential for asserting the §3 rules deterministically.
"""
from __future__ import annotations

import random

from . import engine as E
from .config import GameConfig
from .state import GameState
from .types import Item, ShellType


def to_shell(x) -> ShellType:
    """Accept 'L'/'B' (case-insensitive), 0/1, or a ShellType."""
    if isinstance(x, ShellType):
        return x
    if isinstance(x, str):
        u = x.strip().upper()
        if u in ("L", "LIVE"):
            return ShellType.LIVE
        if u in ("B", "BLANK"):
            return ShellType.BLANK
        raise ValueError(f"bad shell token {x!r}")
    return ShellType.LIVE if int(x) else ShellType.BLANK


def set_shells(state: GameState, seq) -> None:
    """Replace the magazine with an explicit order (index 0 = chamber) and resync
    public counts + clear both players' knowledge to match."""
    shells = [to_shell(x) for x in seq]
    state.shells = shells
    state.live_remaining = sum(1 for s in shells if s == ShellType.LIVE)
    state.blank_remaining = sum(1 for s in shells if s == ShellType.BLANK)
    for k in state.knowledge:
        k.reset()


def give(state: GameState, player: int, item: Item, n: int = 1) -> None:
    state.items[player][int(item)] += n


def controlled_state(
    shells="LB",
    charges=2,
    max_charges: int | None = None,
    current_player: int = 0,
    items0: dict | None = None,
    items1: dict | None = None,
    seed: int = 0,
    mask_wasteful: bool = True,
) -> GameState:
    """Build a state with full control over chamber, charges, and inventories.
    Items are dealt via `items{0,1}` dicts of {Item: count}; loading is disabled so
    the explicit `shells` order is authoritative."""
    if isinstance(charges, int):
        charges = [charges, charges]
    else:
        charges = list(charges)
    mc = max_charges if max_charges is not None else max(*charges, 1)
    cfg = GameConfig(enable_items=False, mask_wasteful=mask_wasteful)
    state = E.new_round(config=cfg, seed=seed, max_charges=mc, first_player=current_player)
    state.charges = charges
    set_shells(state, shells)
    for player, items in ((0, items0), (1, items1)):
        if items:
            for it, count in items.items():
                state.items[player][int(it)] = count
    return state


class _FixedCoin(random.Random):
    """A Random whose `.random()` is pinned (for Expired Medicine tests) while the
    other methods still work off the seed."""

    def __init__(self, value: float, seed: int = 0):
        super().__init__(seed)
        self._value = value

    def random(self) -> float:  # type: ignore[override]
        return self._value


def fixed_coin(state: GameState, value: float) -> None:
    """Force `state.rng.random()` to return `value` (e.g. 0.0 -> heal, 0.9 -> hurt)."""
    state.rng = _FixedCoin(value)
