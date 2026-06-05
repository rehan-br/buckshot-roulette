"""Core enums and constants — the single vocabulary shared by the engine, the
policy/encoder, and (later) the perception layer.

This module is the authoritative definition of the action space (spec §5) and the
item roster (spec §3). Keep it dependency-free so every other layer can import it.
"""
from __future__ import annotations

from enum import IntEnum


class ShellType(IntEnum):
    """A chambered shotgun shell. In color-blind mode: white = LIVE, dark = BLANK."""

    BLANK = 0
    LIVE = 1


class Item(IntEnum):
    """The full 9-item roster (spec §3). Supported in every mode by design."""

    CIGARETTES = 0          # +1 charge (capped at max)
    HAND_SAW = 1            # next shot deals 2 damage (only matters if live); resets after one shot
    MAGNIFYING_GLASS = 2    # reveal the CURRENT chambered shell
    BEER = 3               # eject the current shell without firing (you see it)
    HANDCUFFS = 4          # opponent skips their next turn
    ADRENALINE = 5         # steal + immediately use one opponent item (cannot steal Adrenaline)
    BURNER_PHONE = 6       # reveal type+position of a random NON-current shell
    EXPIRED_MEDICINE = 7   # 50% +2 charges, 50% -1 charge
    INVERTER = 8           # flip the current chambered shell (live<->blank)


NUM_ITEMS = len(Item)        # 9
MAX_ITEM_SLOTS = 8           # each player holds up to 8 items (spec §3)


class Action(IntEnum):
    """Discrete action space (spec §5). A turn is a sequence of item actions
    terminated by exactly one shot action."""

    SHOOT_SELF = 0
    SHOOT_OPPONENT = 1
    USE_CIGARETTES = 2
    USE_HAND_SAW = 3
    USE_MAGNIFYING_GLASS = 4
    USE_BEER = 5
    USE_HANDCUFFS = 6
    USE_ADRENALINE = 7
    USE_BURNER_PHONE = 8
    USE_EXPIRED_MEDICINE = 9
    USE_INVERTER = 10


NUM_ACTIONS = len(Action)    # 11
_FIRST_ITEM_ACTION = Action.USE_CIGARETTES  # == 2

# An item-using action's value is exactly the item's value + 2.
assert all(Action[f"USE_{it.name}"].value == it.value + _FIRST_ITEM_ACTION for it in Item)


def action_to_item(action: int) -> Item:
    """Map an item-using Action -> the Item it uses. Raises for shoot actions."""
    if action < _FIRST_ITEM_ACTION:
        raise ValueError(f"Action {action} is not an item action")
    return Item(action - _FIRST_ITEM_ACTION)


def item_to_action(item: int) -> Action:
    """Map an Item -> the Action that uses it."""
    return Action(item + _FIRST_ITEM_ACTION)


def other(player: int) -> int:
    """The opponent of `player` in this 2-player game."""
    return 1 - player
