"""Drive full games between two policies and measure win-rate (spec §6, §7).

This is the milestone-2 verification harness: it confirms turn logic, reload, and
termination over many seeds, and lets us sanity-check that stronger policies beat
weaker ones (e.g. the Dealer beats a random agent).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import engine as E
from .config import GameConfig
from .dealer import Policy
from .state import GameState


@dataclass
class GameResult:
    winner: int
    steps: int
    shots: int
    sets: int


def play_game(
    policies: tuple[Policy, Policy],
    config: GameConfig | None = None,
    seed: int | None = None,
    rng: random.Random | None = None,
    first_player: int = 0,
    max_steps: int = 10_000,
) -> GameResult:
    """Play one round to completion. `policies[i]` controls player i."""
    state = E.new_round(config=config, rng=rng, seed=seed, first_player=first_player)
    steps = 0
    while state.winner is None:
        if steps >= max_steps:
            raise RuntimeError("game exceeded max_steps; possible non-terminating loop")
        action = policies[state.current_player].choose_action(state)
        E.step(state, action)
        steps += 1
    return GameResult(winner=state.winner, steps=steps, shots=state.turn_count, sets=state.set_index)


@dataclass
class MatchResult:
    games: int
    wins: list[int]              # wins[0], wins[1]
    p0_winrate: float

    def __str__(self) -> str:
        return (f"{self.games} games | P0 {self.wins[0]} ({self.p0_winrate:.1%}) "
                f"vs P1 {self.wins[1]} ({1 - self.p0_winrate:.1%})")


def play_match(
    policies: tuple[Policy, Policy],
    games: int = 1000,
    config: GameConfig | None = None,
    seed: int = 0,
    alternate_first: bool = True,
) -> MatchResult:
    """Play many games; one seeded RNG drives the whole match for reproducibility.
    With `alternate_first`, the starting player alternates to cancel first-move bias."""
    master = random.Random(seed)
    wins = [0, 0]
    for g in range(games):
        sub = random.Random(master.random())
        first = (g % 2) if alternate_first else 0
        res = play_game(policies, config=config, rng=sub, first_player=first)
        wins[res.winner] += 1
    return MatchResult(games=games, wins=wins, p0_winrate=wins[0] / games)
