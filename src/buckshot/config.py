"""Tunable game parameters.

Defaults are reasonable v1 values; the ranges (charges, shells/load, items/set)
are exactly the knobs the `research-buckshot-mechanics` workflow exists to pin
down for real-game fidelity. They are kept here, frozen and in one place, so the
simulator, dealer, and (later) evaluation harness all read the same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .types import NUM_ITEMS


@dataclass(frozen=True)
class GameConfig:
    # Charges (health). Max charges per round chosen uniformly in [charge_min, charge_max].
    charge_min: int = 2
    charge_max: int = 4

    # Shells per load. A load always has >=1 live and >=1 blank, so shells_min must be >=2.
    shells_min: int = 2
    shells_max: int = 8
    # Even/odd balancing (research: MEDIUM confidence, single-sourced but uncontradicted):
    # even totals split evenly (8 -> 4/4); odd totals differ by one (5 -> 3/2 or 2/3).
    # Default on to match observed real loads; set False for a uniform live count.
    balanced_shells: bool = True

    # Items dealt to EACH player at the start of every load (capped by free slots).
    # Default 1..5 matches Double or Nothing, the mode whose pool is exactly our 9 items.
    enable_items: bool = True
    items_per_set_min: int = 1
    items_per_set_max: int = 5
    # Pool to draw dealt items from. Default = all 9 ("support everywhere", spec §0).
    item_pool: tuple[int, ...] = tuple(range(NUM_ITEMS))

    # Action-masking policy. When True, the engine additionally masks strictly
    # wasteful no-ops (smoke at full health, redundant peek/saw, medicine at full).
    # These are still *game-legal*; set False for strict real-UI parity (perception).
    mask_wasteful: bool = True

    def __post_init__(self) -> None:
        if self.shells_min < 2:
            raise ValueError("shells_min must be >= 2 to guarantee >=1 live and >=1 blank")
        if self.shells_min > self.shells_max:
            raise ValueError("shells_min must be <= shells_max")
        if self.charge_min < 1 or self.charge_min > self.charge_max:
            raise ValueError("require 1 <= charge_min <= charge_max")
        if self.items_per_set_min < 0 or self.items_per_set_min > self.items_per_set_max:
            raise ValueError("require 0 <= items_per_set_min <= items_per_set_max")
