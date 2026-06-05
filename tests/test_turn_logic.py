"""Spec §3 — turn logic: who keeps/loses the turn, damage, saw, handcuffs."""
from buckshot import Action, Item, ShellType, legal_actions, step
from buckshot.testkit import controlled_state

LIVE, BLANK = ShellType.LIVE, ShellType.BLANK


def test_shoot_self_blank_keeps_turn():
    s = controlled_state(shells="BL", charges=2, current_player=0)
    res = step(s, Action.SHOOT_SELF)
    assert s.charges == [2, 2]            # blank -> no damage
    assert s.current_player == 0          # turn stays with you
    assert s.total_remaining == 1         # one shell consumed
    assert (s.live_remaining, s.blank_remaining) == (1, 0)
    assert not res.terminal


def test_shoot_self_live_passes_turn():
    s = controlled_state(shells="LB", charges=2, current_player=0)
    res = step(s, Action.SHOOT_SELF)
    assert s.charges == [1, 2]            # you take the hit
    assert s.current_player == 1          # turn passes
    assert not res.terminal


def test_shoot_opponent_blank_passes_turn():
    s = controlled_state(shells="BL", charges=2, current_player=0)
    step(s, Action.SHOOT_OPPONENT)
    assert s.charges == [2, 2]            # blank -> no damage
    assert s.current_player == 1          # shooting opponent always passes


def test_shoot_opponent_live_damages_and_passes():
    s = controlled_state(shells="LB", charges=2, current_player=0)
    step(s, Action.SHOOT_OPPONENT)
    assert s.charges == [2, 1]
    assert s.current_player == 1


def test_saw_doubles_live_damage_and_resets():
    s = controlled_state(shells="LB", charges=3, current_player=0, items0={Item.HAND_SAW: 1})
    step(s, Action.USE_HAND_SAW)
    assert s.saw_active
    step(s, Action.SHOOT_OPPONENT)
    assert s.charges[1] == 1              # 3 - 2 = 1
    assert not s.saw_active               # barrel resets after one shot


def test_saw_on_blank_no_damage_but_still_resets():
    s = controlled_state(shells="BL", charges=3, current_player=0, items0={Item.HAND_SAW: 1})
    step(s, Action.USE_HAND_SAW)
    step(s, Action.SHOOT_SELF)            # blank: no damage, keep turn
    assert s.charges == [3, 3]
    assert not s.saw_active
    assert s.current_player == 0


def test_handcuffs_makes_opponent_skip_giving_extra_turn():
    s = controlled_state(shells="LB", charges=3, current_player=0, items0={Item.HANDCUFFS: 1})
    step(s, Action.USE_HANDCUFFS)
    assert s.cuffed[1]
    step(s, Action.SHOOT_OPPONENT)        # passes to 1, who is cuffed -> skip -> back to 0
    assert s.current_player == 0
    assert not s.cuffed[1]                # cuff consumed by the skip


def test_handcuffs_persist_when_turn_is_kept():
    s = controlled_state(shells="BL", charges=3, current_player=0, items0={Item.HANDCUFFS: 1})
    step(s, Action.USE_HANDCUFFS)
    step(s, Action.SHOOT_SELF)            # blank -> keep turn; opp's cuff should persist
    assert s.current_player == 0
    assert s.cuffed[1]


def test_p_live_matches_remaining_counts():
    s = controlled_state(shells="LLB")
    assert abs(s.p_live() - 2 / 3) < 1e-9


def test_item_use_keeps_turn():
    s = controlled_state(shells="LB", current_player=0, items0={Item.MAGNIFYING_GLASS: 1})
    res = step(s, Action.USE_MAGNIFYING_GLASS)
    assert s.current_player == 0
    assert not res.terminal
    assert legal_actions(s)[Action.SHOOT_SELF]  # must still end the turn with a shot
