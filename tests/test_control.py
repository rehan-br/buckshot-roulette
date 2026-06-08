"""Spec §8/§9 — the closed-loop controller + phase FSM, verified via a simulator-backed
mock (the real perception/actuation need the live game and are out of scope here)."""
from buckshot import GreedyPolicy, HeuristicDealer, RandomPolicy, play_game
from buckshot.control import (
    Actuator,
    Controller,
    GamePhase,
    Perceiver,
    SimulatorBackend,
    phase_of,
)
from buckshot.testkit import controlled_state


def test_phase_classification():
    s = controlled_state(shells="LB", current_player=0)
    assert phase_of(s, agent_id=0) == GamePhase.MY_TURN
    assert phase_of(s, agent_id=1) == GamePhase.OPP_TURN
    s.winner = 1
    assert phase_of(s, agent_id=0) == GamePhase.ROUND_OVER


def test_mock_backend_satisfies_protocols():
    backend = SimulatorBackend(opponent=HeuristicDealer(), seed=0)
    assert isinstance(backend, Perceiver)
    assert isinstance(backend, Actuator)


def test_controller_loop_matches_play_game():
    # The controller driving the mock must reproduce play_game's result exactly:
    # same policies, same seed, same starting player => identical rng consumption.
    for seed in range(60):
        backend = SimulatorBackend(opponent=GreedyPolicy(), agent_id=0, seed=seed, first_player=0)
        ctrl = Controller(backend, backend, HeuristicDealer(), agent_id=0)
        winner = ctrl.play_round()
        ref = play_game((HeuristicDealer(), GreedyPolicy()), seed=seed, first_player=0).winner
        assert winner == ref, (seed, winner, ref)
        assert ctrl.decisions > 0
        assert ctrl.confirm_failures == 0  # every action visibly advanced the state


def test_controller_handles_agent_as_random():
    backend = SimulatorBackend(opponent=HeuristicDealer(), agent_id=0, seed=7)
    ctrl = Controller(backend, backend, RandomPolicy(), agent_id=0)
    winner = ctrl.play_round()
    assert winner in (0, 1)


def test_controller_only_acts_on_its_turn():
    # The mock returns control only on the agent's turn, so phase is always MY_TURN
    # at decision time (no acting during the opponent's turn).
    backend = SimulatorBackend(opponent=HeuristicDealer(), agent_id=0, seed=3)
    ctrl = Controller(backend, backend, HeuristicDealer(), agent_id=0)
    seen = []

    class Spy:
        def perceive(self):
            st = backend.perceive()
            seen.append(phase_of(st, 0))
            return st

    ctrl.perceiver = Spy()
    ctrl.play_round()
    assert all(p in (GamePhase.MY_TURN, GamePhase.ROUND_OVER) for p in seen)
