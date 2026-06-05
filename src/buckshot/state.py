"""Game state containers.

`GameState` is the engine's full ground truth (including the hidden shell order).
`Knowledge` is the *information state* of a single player — only what that player
legitimately knows about the hidden order (from peeks / burner phone). The encoder
(spec §4) reads the current player's `Knowledge`, never the hidden order, so the
observation matches what the deployed agent can actually see on screen.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from .config import GameConfig
from .types import NUM_ITEMS, ShellType


@dataclass
class Knowledge:
    """What one player knows about the hidden shell order.

    `current`: known type of the chambered (offset-0) shell, or None if unknown.
    `future`:  offset (>=1, relative to the current chamber) -> known type, from
               Burner Phone reveals. Offsets shift down as the chamber advances.
    """

    current: ShellType | None = None
    future: dict[int, ShellType] = field(default_factory=dict)

    def clone(self) -> "Knowledge":
        return Knowledge(current=self.current, future=dict(self.future))

    def reset(self) -> None:
        self.current = None
        self.future = {}


@dataclass
class GameState:
    """Full ground-truth state of one round (spec §3).

    Players are indexed 0 and 1. `current_player` is whoever must act next.
    `shells[0]` is the chambered shell (next to be fired); the list order is the
    hidden firing order. `live_remaining`/`blank_remaining` are PUBLIC (shown at
    load and updated as shells are seen) — both players always know the counts.
    """

    config: GameConfig
    rng: object  # random.Random — kept generic to avoid importing random here

    max_charges: int
    charges: list[int]                 # [p0, p1]
    items: list[list[int]]             # [p0_counts[9], p1_counts[9]]; sum per player <= 8

    shells: list[ShellType]            # index 0 = chamber; hidden firing order
    live_remaining: int
    blank_remaining: int

    current_player: int
    saw_active: bool                   # is the barrel sawed for the next shot
    cuffed: list[bool]                 # [p0, p1] "skip your next turn" flags
    knowledge: list[Knowledge]         # per-player information state

    winner: int | None = None          # set when the round ends (loser hit 0 charges)
    set_index: int = 0                 # how many loads have been racked this round
    turn_count: int = 0                # shots fired this round (safety / telemetry)

    @property
    def total_remaining(self) -> int:
        return len(self.shells)

    def p_live(self) -> float:
        """Probability the chambered shell is live, from public counts (spec §3)."""
        n = self.total_remaining
        return self.live_remaining / n if n else 0.0

    def known_current(self, player: int) -> ShellType | None:
        """What `player` legitimately knows about the chambered shell.

        An explicit peek (Magnifying Glass) takes precedence; otherwise the type is
        deducible from the PUBLIC counts whenever only one shell type remains — which
        includes the classic "knows the last shell" case (total == 1) and any point
        where the rest of the load is all-live or all-blank. This is exactly the
        Dealer's `FigureOutShell` deduction; no hidden order is consulted.
        """
        cur = self.knowledge[player].current
        if cur is not None:
            return cur
        if self.live_remaining == 0 and self.blank_remaining > 0:
            return ShellType.BLANK
        if self.blank_remaining == 0 and self.live_remaining > 0:
            return ShellType.LIVE
        return None

    def clone(self) -> "GameState":
        """Deep copy for tree search (expectimax, milestone 3). Config is shared
        (frozen); the RNG is deep-copied so clones diverge independently."""
        s = GameState.__new__(GameState)
        s.config = self.config
        s.rng = copy.deepcopy(self.rng)
        s.max_charges = self.max_charges
        s.charges = list(self.charges)
        s.items = [list(self.items[0]), list(self.items[1])]
        s.shells = list(self.shells)
        s.live_remaining = self.live_remaining
        s.blank_remaining = self.blank_remaining
        s.current_player = self.current_player
        s.saw_active = self.saw_active
        s.cuffed = list(self.cuffed)
        s.knowledge = [self.knowledge[0].clone(), self.knowledge[1].clone()]
        s.winner = self.winner
        s.set_index = self.set_index
        s.turn_count = self.turn_count
        return s
