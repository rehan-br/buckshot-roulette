"""The rules engine — the single source of truth for game mechanics (spec §3).

Pure functions over `GameState`. `step()` mutates the state in place and returns a
`StepResult`. All randomness flows through `state.rng` (a seeded `random.Random`),
so a (config, seed) pair fully determines a game (spec §1, §10).

Turn model (spec §3, §5): a turn is a sequence of item actions terminated by exactly
one shot. Item actions keep the turn with the current player; shot actions resolve
damage and pass/keep the turn per the rules below.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .config import GameConfig
from .state import GameState, Knowledge
from .types import (
    MAX_ITEM_SLOTS,
    NUM_ACTIONS,
    NUM_ITEMS,
    Action,
    Item,
    ShellType,
    action_to_item,
    other,
)

LIVE = ShellType.LIVE
BLANK = ShellType.BLANK


class IllegalActionError(Exception):
    """Raised when `step()` is given an action the mask forbids."""


@dataclass
class StepResult:
    action: int
    events: list           # list of event dicts (see _apply_item_effect / _resolve_shot)
    terminal: bool
    winner: int | None
    reward: float = 0.0    # left for the Gym wrapper (milestone 3) to fill


# --------------------------------------------------------------------------- #
# Round / set setup
# --------------------------------------------------------------------------- #
def new_round(
    config: GameConfig | None = None,
    rng: random.Random | None = None,
    seed: int | None = None,
    max_charges: int | None = None,
    first_player: int = 0,
) -> GameState:
    """Start a fresh round: pick max charges, deal items, rack the first load."""
    config = config or GameConfig()
    if rng is None:
        rng = random.Random(seed)
    if max_charges is None:
        max_charges = rng.randint(config.charge_min, config.charge_max)

    state = GameState(
        config=config,
        rng=rng,
        max_charges=max_charges,
        charges=[max_charges, max_charges],
        items=[[0] * NUM_ITEMS, [0] * NUM_ITEMS],
        shells=[],
        live_remaining=0,
        blank_remaining=0,
        current_player=first_player,
        saw_active=False,
        cuffed=[False, False],
        knowledge=[Knowledge(), Knowledge()],
        winner=None,
        set_index=0,
        turn_count=0,
    )
    _start_new_set(state)
    return state


def _start_new_set(state: GameState) -> None:
    """Rack a new load (the game's `StartRound`): clear cuffs, optionally reset whose
    turn it is, deal items, then load the magazine.

    Single-player fidelity (verified from the decompiled `RoundManager.StartRound`): a
    reload runs the full round-setup path, which clears all handcuffs and hands the first
    turn back to the player — regardless of who emptied the gun. `first_player_each_set`
    controls the turn reset; the very first load of a round keeps `new_round`'s starter.
    """
    is_reload = state.set_index >= 1
    state.set_index += 1
    state.saw_active = False
    state.cuffed = [False, False]  # cuffs are cleared on every re-rack (StartRound)
    if is_reload and state.config.first_player_each_set is not None:
        state.current_player = state.config.first_player_each_set
    _deal_items(state)
    _load_magazine(state)


def _load_magazine(state: GameState) -> None:
    """Generate a hidden, shuffled load with >=1 live and >=1 blank (spec §3)."""
    cfg = state.config
    total = state.rng.randint(cfg.shells_min, cfg.shells_max)
    if cfg.balanced_shells:
        # even -> exact half; odd -> half rounded down or up (the extra shell is random)
        live = total // 2 + (state.rng.randint(0, 1) if total % 2 else 0)
    else:
        live = state.rng.randint(1, total - 1)  # uniform; still >=1 live and >=1 blank
    seq = [LIVE] * live + [BLANK] * (total - live)
    state.rng.shuffle(seq)
    state.shells = seq
    state.live_remaining = live
    state.blank_remaining = total - live
    for k in state.knowledge:  # new shells => prior reveals are void
        k.reset()


def _deal_items(state: GameState) -> None:
    cfg = state.config
    if not cfg.enable_items:
        return
    for p in (0, 1):
        n = state.rng.randint(cfg.items_per_set_min, cfg.items_per_set_max)
        free = MAX_ITEM_SLOTS - sum(state.items[p])
        for _ in range(min(n, free)):
            state.items[p][state.rng.choice(cfg.item_pool)] += 1


# --------------------------------------------------------------------------- #
# Legality / action masking (spec §5)
# --------------------------------------------------------------------------- #
def legal_actions(state: GameState) -> list[bool]:
    """Boolean mask of length NUM_ACTIONS for the current player.

    Shooting (self/opponent) is always legal — there is always >=1 chambered shell
    when it is someone's turn. Item actions require ownership plus item-specific
    legality; with config.mask_wasteful, strictly-pointless no-ops are also masked.
    """
    p = state.current_player
    items = state.items[p]
    mask = [False] * NUM_ACTIONS
    mask[Action.SHOOT_SELF] = True
    mask[Action.SHOOT_OPPONENT] = True

    for it in Item:
        act = it + 2
        if items[it] <= 0:
            continue
        if it == Item.ADRENALINE:
            mask[act] = _has_stealable(state, p)
        else:
            mask[act] = _item_enabled(state, p, it)
    return mask


def _item_enabled(state: GameState, p: int, item: Item) -> bool:
    """Would `use item` be legal if player p owned it? (ownership checked separately).

    Hard rules are always enforced; wasteful no-ops only when config.mask_wasteful.
    Adrenaline returns False here — it is handled via `_has_stealable` and is never a
    valid Adrenaline *steal* target ("cannot steal Adrenaline", spec §3).
    """
    waste = state.config.mask_wasteful
    opp = other(p)
    if item == Item.ADRENALINE:
        return False
    if item == Item.HANDCUFFS:
        return not state.cuffed[opp]                          # can't re-cuff
    if item == Item.BURNER_PHONE:
        return state.total_remaining >= 2                     # needs a non-current shell
    if item == Item.CIGARETTES:
        return not (waste and state.charges[p] >= state.max_charges)
    if item == Item.EXPIRED_MEDICINE:
        # At full health it is strictly bad (50% nothing / 50% -1) -> wasteful.
        return not (waste and state.charges[p] >= state.max_charges)
    if item == Item.HAND_SAW:
        return not (waste and state.saw_active)               # re-sawing is pointless
    if item == Item.MAGNIFYING_GLASS:
        known = state.known_current(p) is not None
        return not (waste and known)                          # peeking a known shell is pointless
    # BEER and INVERTER are always legal when owned and shells exist.
    return True


def _stealable_targets(state: GameState, p: int) -> list[int]:
    """Opponent items player p could legally steal-and-use via Adrenaline."""
    opp = other(p)
    return [
        it for it in range(NUM_ITEMS)
        if it != Item.ADRENALINE and state.items[opp][it] > 0 and _item_enabled(state, p, it)
    ]


def _has_stealable(state: GameState, p: int) -> bool:
    return len(_stealable_targets(state, p)) > 0


# --------------------------------------------------------------------------- #
# Step
# --------------------------------------------------------------------------- #
def step(state: GameState, action: int) -> StepResult:
    """Apply one action for the current player. Mutates `state`."""
    if state.winner is not None:
        raise RuntimeError("step() called on a finished round")
    mask = legal_actions(state)
    if not (0 <= action < NUM_ACTIONS) or not mask[action]:
        raise IllegalActionError(f"Action {action} is illegal in this state")

    p = state.current_player
    events: list = []

    if action in (Action.SHOOT_SELF, Action.SHOOT_OPPONENT):
        target = p if action == Action.SHOOT_SELF else other(p)
        shell = _resolve_shot(state, shooter=p, target=target, events=events)
        state.turn_count += 1
        if _check_terminal(state):
            return StepResult(action, events, True, state.winner)
        keep_turn = action == Action.SHOOT_SELF and shell == BLANK
        if not keep_turn:
            state.current_player = other(p)
            _resolve_cuff_skip(state)
        if not state.shells:
            _start_new_set(state)
        return StepResult(action, events, False, None)

    # Item action: keeps the turn with p.
    _use_item(state, p, action_to_item(action), events)
    if _check_terminal(state):
        return StepResult(action, events, True, state.winner)
    if not state.shells:  # a Beer (or stolen Beer) emptied the magazine mid-turn
        _start_new_set(state)
    return StepResult(action, events, False, None)


def _check_terminal(state: GameState) -> bool:
    if state.charges[0] > 0 and state.charges[1] > 0:
        return False
    # Only one player can ever hit 0 from a single action; pick the survivor.
    state.winner = 0 if state.charges[0] > 0 else 1
    return True


def _resolve_cuff_skip(state: GameState) -> None:
    """If the player about to act is cuffed, consume the cuff and pass back."""
    guard = 0
    while state.cuffed[state.current_player] and guard < 4:
        state.cuffed[state.current_player] = False
        state.current_player = other(state.current_player)
        guard += 1


# --------------------------------------------------------------------------- #
# Shot resolution
# --------------------------------------------------------------------------- #
def _resolve_shot(state: GameState, shooter: int, target: int, events: list) -> ShellType:
    shell = _advance_chamber(state)
    dmg = 2 if state.saw_active else 1
    state.saw_active = False  # barrel resets after one shot (spec §3)
    dealt = 0
    if shell == LIVE:
        dealt = min(dmg, state.charges[target])
        _damage(state, target, dmg)
    events.append(
        {"type": "shot", "shooter": shooter, "target": target,
         "shell": int(shell), "damage": dealt}
    )
    return shell


def _advance_chamber(state: GameState) -> ShellType:
    """Pop the chambered shell, update public counts, and shift both players'
    knowledge down one offset (offset 1 becomes the new current)."""
    shell = state.shells.pop(0)
    if shell == LIVE:
        state.live_remaining -= 1
    else:
        state.blank_remaining -= 1
    for k in state.knowledge:
        k.current = k.future.get(1)
        k.future = {off - 1: v for off, v in k.future.items() if off >= 2}
    return shell


# --------------------------------------------------------------------------- #
# Items (spec §3)
# --------------------------------------------------------------------------- #
def _use_item(state: GameState, p: int, item: Item, events: list) -> None:
    state.items[p][item] -= 1
    _apply_item_effect(state, p, item, events)


def _apply_item_effect(state: GameState, p: int, item: Item, events: list) -> None:
    """Apply an item's effect for player p WITHOUT consuming inventory.

    Used directly by `_use_item` (after consuming) and by Adrenaline to resolve a
    stolen item. Each branch appends an event for logging / the debug HUD.
    """
    opp = other(p)
    if item == Item.CIGARETTES:
        _heal(state, p, 1)
        events.append({"type": "heal", "player": p, "amount": 1, "item": int(item)})

    elif item == Item.HAND_SAW:
        state.saw_active = True
        events.append({"type": "saw", "player": p})

    elif item == Item.MAGNIFYING_GLASS:
        state.knowledge[p].current = state.shells[0]
        events.append({"type": "peek", "player": p, "shell": int(state.shells[0])})

    elif item == Item.BEER:
        ejected = _advance_chamber(state)
        events.append({"type": "beer", "player": p, "shell": int(ejected)})

    elif item == Item.HANDCUFFS:
        state.cuffed[opp] = True
        events.append({"type": "cuff", "player": p, "target": opp})

    elif item == Item.ADRENALINE:
        target = _choose_adrenaline_target(state, p)
        assert target != Item.ADRENALINE, "Adrenaline cannot steal Adrenaline"
        state.items[opp][target] -= 1
        events.append({"type": "adrenaline", "player": p, "stole": int(target)})
        _apply_item_effect(state, p, Item(target), events)  # use the stolen item now

    elif item == Item.BURNER_PHONE:
        idx = state.rng.randrange(1, len(state.shells))  # a random NON-current shell
        state.knowledge[p].future[idx] = state.shells[idx]
        events.append({"type": "burner", "player": p, "offset": idx, "shell": int(state.shells[idx])})

    elif item == Item.EXPIRED_MEDICINE:
        if state.rng.random() < 0.5:
            _heal(state, p, 2)
            events.append({"type": "medicine", "player": p, "result": "heal", "amount": 2})
        else:
            _damage(state, p, 1)
            events.append({"type": "medicine", "player": p, "result": "hurt", "amount": 1})

    elif item == Item.INVERTER:
        _invert_current(state)
        events.append({"type": "invert", "player": p})


def _choose_adrenaline_target(state: GameState, p: int) -> int:
    """v1 auto-resolve (spec §5): steal the most useful legally-usable opponent item.

    Exposed as a single function so milestone 3 can replace it with a masked
    sub-action driven by the policy. Never returns Adrenaline.
    """
    targets = set(_stealable_targets(state, p))
    hurt = state.charges[p] < state.max_charges
    pref: list[int] = []
    if hurt:
        pref.append(Item.CIGARETTES)
    pref += [
        Item.MAGNIFYING_GLASS, Item.HAND_SAW, Item.HANDCUFFS,
        Item.INVERTER, Item.BURNER_PHONE, Item.BEER,
    ]
    if hurt:
        pref.append(Item.EXPIRED_MEDICINE)
    for it in pref:
        if it in targets:
            return it
    return sorted(targets)[0]  # deterministic fallback (e.g. medicine while at full)


def _invert_current(state: GameState) -> None:
    # Capture who knew the shell BEFORE the flip — by an explicit peek OR by deduction
    # from the public counts (e.g. no blanks left => it's live). Anyone who knew the old
    # value knows the new one, which enables the "invert a known-live -> shoot self safely
    # -> then shoot the opponent" combo.
    pre_known = [state.known_current(0), state.known_current(1)]
    cur = state.shells[0]
    new = BLANK if cur == LIVE else LIVE
    state.shells[0] = new
    if new == LIVE:
        state.live_remaining += 1
        state.blank_remaining -= 1
    else:
        state.live_remaining -= 1
        state.blank_remaining += 1
    for p in (0, 1):
        if pre_known[p] is not None:
            state.knowledge[p].current = new


# --------------------------------------------------------------------------- #
# Charges
# --------------------------------------------------------------------------- #
def _heal(state: GameState, p: int, amount: int) -> None:
    state.charges[p] = min(state.max_charges, state.charges[p] + amount)


def _damage(state: GameState, p: int, amount: int) -> None:
    state.charges[p] = max(0, state.charges[p] - amount)
