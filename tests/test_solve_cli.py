"""Tests for the `buckshot.solve` command-line front end.

These pin the CLI's behaviour to the underlying `EndgameSolver` (so the two can never
silently diverge), check the argument/validation contract, and lock in the known-exact
values for trivially decidable states.
"""
from __future__ import annotations

import pytest

from buckshot import solve as cli
from buckshot.solver import OPP, SELF, EndgameSolver
from buckshot.types import Action


def run(*argv: str) -> tuple[int, float]:
    """Parse argv and solve, returning (action, value) without printing."""
    args = cli.build_parser().parse_args(list(argv))
    assert cli._validate(args) is None
    return cli.solve(args)


def test_all_live_is_a_certain_win_and_shoots_opponent():
    # One live shell, nothing blank: shooting the opponent always lands -> P0 wins.
    action, value = run("--c0", "1", "--c1", "1", "--live", "1", "--blank", "0")
    assert action == OPP
    assert value == pytest.approx(1.0)


def test_all_blank_keeps_turn_by_self_shooting():
    # Only blanks remain: self-shooting is free and keeps the turn; opponent shot wastes it.
    action, _ = run("--c0", "2", "--c1", "2", "--live", "0", "--blank", "1")
    assert action == SELF


def test_cli_matches_solver_single_load():
    action, value = run("--c0", "2", "--c1", "2", "--live", "3", "--blank", "2")
    solver = EndgameSolver()
    assert action == solver.optimal_action(2, 2, 3, 2, 0)
    assert value == pytest.approx(solver.minimax_value(2, 2, 3, 2, 0))


def test_full_flag_uses_reload_aware_solver():
    args = cli.build_parser().parse_args(
        ["--c0", "2", "--c1", "2", "--live", "3", "--blank", "2", "--full"]
    )
    assert args.full is True
    action, value = cli.solve(args)
    assert 0.0 <= value <= 1.0
    assert action in (SELF, OPP)


def test_value_is_always_player0_score_regardless_of_cur():
    # `value` is defined as P0's expected score; switching `cur` must not flip it.
    _, v_cur0 = run("--c0", "2", "--c1", "3", "--live", "2", "--blank", "2", "--cur", "0")
    _, v_cur1 = run("--c0", "2", "--c1", "3", "--live", "2", "--blank", "2", "--cur", "1")
    solver = EndgameSolver()
    assert v_cur0 == pytest.approx(solver.minimax_value(2, 3, 2, 2, 0))
    assert v_cur1 == pytest.approx(solver.minimax_value(2, 3, 2, 2, 1))


@pytest.mark.parametrize(
    "argv,reason",
    [
        (["--c0", "0", "--c1", "2", "--live", "1", "--blank", "1"], "charges"),
        (["--c0", "2", "--c1", "2", "--live", "0", "--blank", "0"], "empty"),
        (["--c0", "2", "--c1", "2", "--live", "-1", "--blank", "1"], "negative"),
    ],
)
def test_validate_rejects_impossible_states(argv, reason):
    args = cli.build_parser().parse_args(argv)
    assert cli._validate(args) is not None


def test_main_exit_codes(capsys):
    assert cli.main(["--c0", "1", "--c1", "1", "--live", "1", "--blank", "0"]) == 0
    out = capsys.readouterr().out
    assert "SHOOT_OPPONENT" in out
    # Invalid state -> exit code 2, message on stderr.
    assert cli.main(["--c0", "2", "--c1", "2", "--live", "0", "--blank", "0"]) == 2
    assert "error" in capsys.readouterr().err


def test_format_result_reports_action_name():
    args = cli.build_parser().parse_args(["--c0", "1", "--c1", "1", "--live", "1", "--blank", "0"])
    text = cli.format_result(args, OPP, 1.0)
    assert Action.SHOOT_OPPONENT.name in text
    assert "win probability" in text
