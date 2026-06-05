"""Spec §3 — charges/health: damage floor, death, healing cap."""
from buckshot import Action, Item, legal_actions, step
from buckshot.testkit import controlled_state, fixed_coin


def test_damage_floors_at_zero_and_ends_round():
    s = controlled_state(shells="L", charges=1, current_player=0)
    res = step(s, Action.SHOOT_OPPONENT)   # opponent 1 -> 0
    assert res.terminal
    assert res.winner == 0
    assert s.charges[1] == 0


def test_self_live_can_kill_yourself():
    s = controlled_state(shells="L", charges=1, current_player=0)
    res = step(s, Action.SHOOT_SELF)
    assert res.terminal
    assert res.winner == 1


def test_saw_overkill_floors_at_zero():
    s = controlled_state(shells="L", charges=1, current_player=0, items0={Item.HAND_SAW: 1})
    step(s, Action.USE_HAND_SAW)           # next shot deals 2
    res = step(s, Action.SHOOT_OPPONENT)   # 1 - 2 -> floored at 0
    assert res.terminal and res.winner == 0
    assert s.charges[1] == 0


def test_cigarettes_heal_one():
    s = controlled_state(shells="LB", charges=[1, 3], max_charges=4, items0={Item.CIGARETTES: 1})
    step(s, Action.USE_CIGARETTES)
    assert s.charges[0] == 2


def test_healing_caps_at_max_no_overheal():
    s = controlled_state(
        shells="LB", charges=[2, 2], max_charges=3,
        items0={Item.CIGARETTES: 3}, mask_wasteful=False,
    )
    step(s, Action.USE_CIGARETTES)         # 2 -> 3
    step(s, Action.USE_CIGARETTES)         # capped at 3
    assert s.charges[0] == 3


def test_smoking_at_full_is_masked_when_wasteful():
    s = controlled_state(shells="LB", charges=[3, 3], max_charges=3, items0={Item.CIGARETTES: 1})
    assert not legal_actions(s)[Action.USE_CIGARETTES]


def test_expired_medicine_heals_two_or_hurts_one():
    s = controlled_state(shells="LB", charges=[1, 3], max_charges=4, items0={Item.EXPIRED_MEDICINE: 2})
    fixed_coin(s, 0.0)                      # < 0.5 -> +2
    step(s, Action.USE_EXPIRED_MEDICINE)
    assert s.charges[0] == 3
    fixed_coin(s, 0.9)                      # >= 0.5 -> -1
    step(s, Action.USE_EXPIRED_MEDICINE)
    assert s.charges[0] == 2


def test_expired_medicine_heal_caps_at_max():
    s = controlled_state(shells="LB", charges=[3, 3], max_charges=4, items0={Item.EXPIRED_MEDICINE: 1})
    fixed_coin(s, 0.0)                      # +2 but capped
    step(s, Action.USE_EXPIRED_MEDICINE)
    assert s.charges[0] == 4


def test_expired_medicine_can_kill_self():
    s = controlled_state(shells="LB", charges=[1, 3], max_charges=4, items0={Item.EXPIRED_MEDICINE: 1})
    fixed_coin(s, 0.9)                      # -1 -> 0
    res = step(s, Action.USE_EXPIRED_MEDICINE)
    assert res.terminal and res.winner == 1
    assert s.charges[0] == 0
