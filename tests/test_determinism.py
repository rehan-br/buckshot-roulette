"""Spec §1/§10 — the simulator is seeded and deterministic; clones are independent."""
from buckshot import (
    Action,
    GameConfig,
    RandomPolicy,
    legal_actions,
    new_round,
    play_game,
    step,
)
from buckshot.testkit import controlled_state


def _trajectory(seed):
    s = new_round(seed=seed)
    pol = RandomPolicy()
    traj = []
    steps = 0
    while s.winner is None and steps < 5000:
        a = pol.choose_action(s)
        step(s, a)
        traj.append((int(a), tuple(s.charges), s.current_player, s.total_remaining))
        steps += 1
    return s.winner, traj


def test_same_seed_reproduces_full_trajectory():
    assert _trajectory(7) == _trajectory(7)
    assert _trajectory(42) == _trajectory(42)


def test_same_seed_same_match_result():
    pol = (RandomPolicy(), RandomPolicy())
    r1 = play_game(pol, config=GameConfig(), seed=123)
    r2 = play_game(pol, config=GameConfig(), seed=123)
    assert (r1.winner, r1.steps, r1.shots, r1.sets) == (r2.winner, r2.steps, r2.shots, r2.sets)


def test_clone_is_independent_of_original():
    s = controlled_state(shells="LBLB", charges=3, current_player=0)
    c = s.clone()
    step(s, Action.SHOOT_OPPONENT)
    # The clone must not see the mutation.
    assert c.total_remaining == 4
    assert c.charges == [3, 3]
    assert c.current_player == 0
    assert legal_actions(c)[Action.SHOOT_SELF]
