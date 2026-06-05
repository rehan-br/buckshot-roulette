"""Opponent policies (spec §6).

`Policy` is the swappable `OpponentPolicy` interface. `HeuristicDealer` approximates
the documented in-game Dealer; it is the primary training target. `RandomPolicy` and
`GreedyPolicy` are baselines (milestone 2). None of them cheat: they read only the
acting player's `Knowledge` plus the public shell counts — the same information a
deployed agent has. The "Dealer always knows the last shell" behavior falls out for
free, since the last shell's type is determined by the public counts.

The Dealer's item use is intentionally a v1 (cigarettes / peek / saw / cuffs). The
`research-buckshot-mechanics` workflow exists to refine these rules toward the real
Dealer (spec §6, §11), which is the main lever for real-world win-rate.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod

from . import engine as E
from .state import GameState
from .types import Action, Item, ShellType, other


class Policy(ABC):
    """Chooses one legal action for `state.current_player`. Stateless across calls;
    it reads the live state each time, so it naturally handles multi-action turns
    (use an item, get called again, then shoot)."""

    @abstractmethod
    def choose_action(self, state: GameState) -> int: ...


def _rng(policy_rng, state: GameState) -> random.Random:
    return policy_rng if policy_rng is not None else state.rng


class RandomPolicy(Policy):
    """Uniformly random over legal actions. Terminates because every item action
    consumes an item, so each turn reaches a shot in finitely many steps."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng

    def choose_action(self, state: GameState) -> int:
        mask = E.legal_actions(state)
        legal = [a for a, ok in enumerate(mask) if ok]
        return _rng(self.rng, state).choice(legal)


class GreedyPolicy(Policy):
    """Plays the probabilities with minimal item use: smoke when hurt, peek when
    uncertain, then shoot the better-EV target. A simple, honest baseline."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng

    def choose_action(self, state: GameState) -> int:
        p = state.current_player
        mask = E.legal_actions(state)
        rng = _rng(self.rng, state)

        if mask[Action.USE_CIGARETTES] and state.charges[p] < state.max_charges:
            return Action.USE_CIGARETTES

        cur = state.known_current(p)
        if cur is None and mask[Action.USE_MAGNIFYING_GLASS]:
            return Action.USE_MAGNIFYING_GLASS

        if cur == ShellType.LIVE:
            return Action.SHOOT_OPPONENT
        if cur == ShellType.BLANK:
            return Action.SHOOT_SELF
        p_live = state.p_live()
        if p_live > 0.5:
            return Action.SHOOT_OPPONENT
        if p_live < 0.5:
            return Action.SHOOT_SELF
        return Action.SHOOT_OPPONENT if rng.random() < 0.5 else Action.SHOOT_SELF


class HeuristicDealer(Policy):
    """Faithful model of the in-game single-player Dealer (`DealerIntelligence.gd`,
    verified by decompilation — see docs/game-mechanics.md).

    It is deterministic given the known state — no bluffing, no opponent modeling.
    Each turn it chains items greedily in a FIXED priority (never saving them), then
    shoots. Randomness mirrors the source exactly: the who-to-shoot coin flip,
    Expired Medicine, the Burner Phone index (resolved in the engine), and the
    secondary hand-saw gamble.

    `endless=True` models Double or Nothing — it plays the live/blank ratio on an
    unknown shell. This is the right default because our 9-item roster IS the DoN
    item pool. `endless=False` models Story Mode, where an unknown shell is a blind
    50/50 (the Dealer there does NOT use the ratio).
    """

    def __init__(self, endless: bool = True, rng: random.Random | None = None):
        self.endless = endless
        self.rng = rng

    def choose_action(self, state: GameState) -> int:
        # Once the barrel is sawed we have committed to hitting the opponent — enforce
        # the invariant for the WHOLE turn, before the item phase, so we don't inject
        # post-saw item/RNG use the real Dealer never performs (it shoots immediately).
        if state.saw_active:
            return Action.SHOOT_OPPONENT
        item = self._maybe_use_item(state)
        if item is not None:
            return item
        return self._decide_shot(state)

    def _maybe_use_item(self, state: GameState):
        """Return the first eligible item action in the Dealer's fixed priority, or
        None to proceed to the shot. (The env calls us again after each item, which
        reproduces the source's post-item recursion.)"""
        p = state.current_player
        mask = E.legal_actions(state)
        cur = state.known_current(p)
        total = state.total_remaining
        items = state.items[p]
        hurt = state.charges[p] < state.max_charges

        # 1. Magnifying Glass — resolve an unknown shell.
        if cur is None and mask[Action.USE_MAGNIFYING_GLASS]:
            return Action.USE_MAGNIFYING_GLASS
        # 2. Cigarettes — heal whenever damaged.
        if hurt and mask[Action.USE_CIGARETTES]:
            return Action.USE_CIGARETTES
        # 3. Expired Medicine — backup heal: damaged, out of cigarettes, and not at 1 HP.
        if (hurt and state.charges[p] != 1 and items[Item.CIGARETTES] == 0
                and mask[Action.USE_EXPIRED_MEDICINE]):
            return Action.USE_EXPIRED_MEDICINE
        # 4. Beer — eject any shell not known to be live (over-uses beer, by design).
        if cur != ShellType.LIVE and total > 1 and mask[Action.USE_BEER]:
            return Action.USE_BEER
        # 5. Handcuffs — cuff for tempo (never on the final shell).
        if total > 1 and mask[Action.USE_HANDCUFFS]:
            return Action.USE_HANDCUFFS
        # 6. Hand Saw (primary) — double a KNOWN-live shot.
        if cur == ShellType.LIVE and not state.saw_active and mask[Action.USE_HAND_SAW]:
            return Action.USE_HAND_SAW
        # 7. Burner Phone — gather intel while plenty of shells remain.
        if total > 2 and mask[Action.USE_BURNER_PHONE]:
            return Action.USE_BURNER_PHONE
        # 8. Inverter — only flip a KNOWN-blank into a live (then it will shoot the opponent).
        if cur == ShellType.BLANK and mask[Action.USE_INVERTER]:
            return Action.USE_INVERTER
        # Adrenaline — steal + use, but only when it clearly helps.
        if mask[Action.USE_ADRENALINE] and self._adrenaline_worth_it(state):
            return Action.USE_ADRENALINE
        return None

    def _decide_shot(self, state: GameState) -> int:
        p = state.current_player
        mask = E.legal_actions(state)
        cur = state.known_current(p)
        # A sawed barrel means we already committed to the opponent.
        if state.saw_active:
            return Action.SHOOT_OPPONENT
        # Secondary saw gamble: unknown shell, holding an unused saw, can't peek.
        if cur is None and mask[Action.USE_HAND_SAW]:
            if self._coinflip(state) == 1:        # gamble says "shoot opponent"
                return Action.USE_HAND_SAW        # saw now; next call -> SHOOT_OPPONENT
            return Action.SHOOT_SELF
        return Action.SHOOT_OPPONENT if self._target_opp(state, cur) else Action.SHOOT_SELF

    def _target_opp(self, state: GameState, cur) -> bool:
        if cur == ShellType.LIVE:
            return True
        if cur == ShellType.BLANK:
            return False
        return self._coinflip(state) == 1

    def _coinflip(self, state: GameState) -> int:
        """0 = shoot self, 1 = shoot opponent. Ratio-weighted in endless, else 50/50."""
        if self.endless:
            if state.live_remaining > state.blank_remaining:
                return 1
            if state.blank_remaining > state.live_remaining:
                return 0
        return 1 if _rng(self.rng, state).random() < 0.5 else 0

    def _adrenaline_worth_it(self, state: GameState) -> bool:
        """Steal only items we'd immediately benefit from; the engine picks the
        concrete target via the same valuation."""
        p = state.current_player
        opp = other(p)
        cur = state.known_current(p)
        opp_items = state.items[opp]
        hurt = state.charges[p] < state.max_charges
        if hurt and opp_items[Item.CIGARETTES] > 0:
            return True
        if cur is None and opp_items[Item.MAGNIFYING_GLASS] > 0:
            return True
        if cur == ShellType.LIVE and not state.saw_active and opp_items[Item.HAND_SAW] > 0:
            return True
        if state.total_remaining > 1 and not state.cuffed[opp] and opp_items[Item.HANDCUFFS] > 0:
            return True
        return False
