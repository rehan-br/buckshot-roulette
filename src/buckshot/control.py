"""Closed-loop control: Perceiver -> Policy -> Actuator (spec §8/§9).

This is the seam between the (verified) brain and the (real-game) body. The brain —
engine state contract, encoder, policy — is tested elsewhere. Here we define the
*interfaces* the perception/actuation layers must satisfy and the controller + phase
state machine that drive them, then provide a **simulator-backed mock** so the entire
loop is unit-testable end-to-end without the real game.

Real implementations (`mss`/OpenCV perception, `pynput` actuation) plug into the same
`Perceiver`/`Actuator` protocols; they need the live game to calibrate and verify, so
they are intentionally not built here (see docs/strategy.md "Next steps").
"""
from __future__ import annotations

from enum import Enum, auto
from typing import Protocol, runtime_checkable

from . import engine as E
from .config import GameConfig
from .dealer import Policy
from .state import GameState


class GamePhase(Enum):
    """What the screen is showing. The mock only ever produces MY_TURN / OPP_TURN /
    ROUND_OVER; a real perceiver additionally classifies MENU / LOAD_REVEAL / ANIMATING
    from on-screen cues so we sample state only on stable frames (spec §8)."""

    MENU = auto()
    LOAD_REVEAL = auto()
    MY_TURN = auto()
    ANIMATING = auto()
    OPP_TURN = auto()
    ROUND_OVER = auto()


def phase_of(state: GameState, agent_id: int) -> GamePhase:
    """Classify a reconstructed game state (the part derivable from engine state)."""
    if state.winner is not None:
        return GamePhase.ROUND_OVER
    return GamePhase.MY_TURN if state.current_player == agent_id else GamePhase.OPP_TURN


@runtime_checkable
class Perceiver(Protocol):
    """Reconstruct the current game state from the screen. The returned `GameState`
    need only be accurate in the fields the encoder/mask read (counts, charges, items,
    flags, the agent's own knowledge) — never the hidden shell order (spec §4)."""

    def perceive(self) -> GameState: ...


@runtime_checkable
class Actuator(Protocol):
    """Carry out an action in the game (pick up gun / use item / aim+click)."""

    def act(self, action: int, state: GameState) -> None: ...


class Controller:
    """Drives one round: perceive -> (on our turn) decide + act + confirm -> repeat.

    `confirm=True` re-perceives after acting and checks the state actually changed
    (spec §9: treat actuation as fallible). `on_wait` is called while it's not our turn
    (a real loop waits for the opponent / animations to settle; the mock never needs it).
    """

    def __init__(
        self,
        perceiver: Perceiver,
        actuator: Actuator,
        policy: Policy,
        agent_id: int = 0,
        confirm: bool = True,
        max_decisions: int = 10_000,
        on_wait=None,
    ):
        self.perceiver = perceiver
        self.actuator = actuator
        self.policy = policy
        self.agent_id = agent_id
        self.confirm = confirm
        self.max_decisions = max_decisions
        self.on_wait = on_wait
        self.decisions = 0
        self.confirm_failures = 0

    def play_round(self) -> int | None:
        """Play until the round ends; return the winner (agent_id / opponent) or None
        if it bailed out (too many decisions / stuck waiting)."""
        waits = 0
        while self.decisions < self.max_decisions:
            state = self.perceiver.perceive()
            phase = phase_of(state, self.agent_id)

            if phase == GamePhase.ROUND_OVER:
                return state.winner
            if phase == GamePhase.MY_TURN:
                waits = 0
                action = self.policy.choose_action(state)
                before = state.clone() if self.confirm else None  # snapshot pre-action
                self.actuator.act(action, state)
                self.decisions += 1
                if self.confirm and not self._confirm(before):
                    self.confirm_failures += 1
            else:  # OPP_TURN / ANIMATING — wait for the screen to come back to us
                if self.on_wait is not None:
                    self.on_wait()
                waits += 1
                if waits > self.max_decisions:
                    return None
        return None

    def _confirm(self, before: GameState) -> bool:
        """Re-perceive and verify the action registered (state advanced vs the pre-action
        snapshot). A real loop retries/aborts on mismatch; here we just count it."""
        after = self.perceiver.perceive()
        return (
            after.winner is not None
            or after.current_player != before.current_player
            or after.total_remaining != before.total_remaining
            or after.charges != before.charges
            or after.items != before.items
            or after.saw_active != before.saw_active
        )


class SimulatorBackend:
    """A mock Perceiver+Actuator backed by a live engine game — the test double for the
    real screen/mouse. `perceive()` returns the current engine state; `act()` applies the
    action and auto-plays the opponent's turns, so the controller only ever sees its own
    decision points (exactly like the real game returning control)."""

    def __init__(
        self,
        opponent: Policy,
        agent_id: int = 0,
        config: GameConfig | None = None,
        seed: int | None = None,
        first_player: int = 0,
    ):
        self.opponent = opponent
        self.agent_id = agent_id
        self.state = E.new_round(config=config, seed=seed, first_player=first_player)
        self._autoplay_opponent()

    def perceive(self) -> GameState:
        return self.state

    def act(self, action: int, state: GameState) -> None:
        E.step(self.state, action)
        if self.state.winner is None:
            self._autoplay_opponent()

    def _autoplay_opponent(self) -> None:
        guard = 0
        while (
            self.state.winner is None
            and self.state.current_player != self.agent_id
            and guard < 10_000
        ):
            E.step(self.state, self.opponent.choose_action(self.state))
            guard += 1
