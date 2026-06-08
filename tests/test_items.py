"""Spec §3 — each of the 9 items, including knowledge bookkeeping."""
from buckshot import Action, Item, ShellType, legal_actions, step
from buckshot.testkit import controlled_state

LIVE, BLANK = ShellType.LIVE, ShellType.BLANK


def test_magnifying_glass_reveals_only_to_user():
    s = controlled_state(shells="LB", current_player=0, items0={Item.MAGNIFYING_GLASS: 1})
    step(s, Action.USE_MAGNIFYING_GLASS)
    assert s.knowledge[0].current == LIVE
    assert s.knowledge[1].current is None


def test_handcuffs_set_opponent_flag():
    s = controlled_state(shells="LB", current_player=0, items0={Item.HANDCUFFS: 1})
    step(s, Action.USE_HANDCUFFS)
    assert s.cuffed[1] and not s.cuffed[0]


def test_inverter_flips_current_shell_and_counts():
    s = controlled_state(shells="LB", current_player=0, items0={Item.INVERTER: 1})
    step(s, Action.USE_INVERTER)
    assert s.shells[0] == BLANK
    assert (s.live_remaining, s.blank_remaining) == (0, 2)


def test_inverter_updates_known_current():
    s = controlled_state(shells="LB", current_player=0,
                         items0={Item.INVERTER: 1, Item.MAGNIFYING_GLASS: 1})
    step(s, Action.USE_MAGNIFYING_GLASS)
    assert s.knowledge[0].current == LIVE
    step(s, Action.USE_INVERTER)
    assert s.knowledge[0].current == BLANK    # the player watched it flip


def test_burner_phone_reveals_a_noncurrent_shell():
    s = controlled_state(shells="LBLB", current_player=0, items0={Item.BURNER_PHONE: 1}, seed=3)
    step(s, Action.USE_BURNER_PHONE)
    fut = s.knowledge[0].future
    assert len(fut) == 1
    (offset, value), = fut.items()
    assert offset >= 1
    assert value == s.shells[offset]          # recorded value matches the real shell


def test_burner_phone_masked_with_one_shell():
    s = controlled_state(shells="L", current_player=0, items0={Item.BURNER_PHONE: 1})
    assert not legal_actions(s)[Action.USE_BURNER_PHONE]


def test_adrenaline_steals_and_immediately_uses_item():
    # Hurt; opponent has cigarettes -> steal cigarettes and heal me now.
    s = controlled_state(shells="LB", charges=[1, 3], max_charges=4, current_player=0,
                         items0={Item.ADRENALINE: 1}, items1={Item.CIGARETTES: 1})
    step(s, Action.USE_ADRENALINE)
    assert s.charges[0] == 2                   # healed by the stolen cigarettes
    assert s.items[0][Item.ADRENALINE] == 0    # adrenaline consumed
    assert s.items[1][Item.CIGARETTES] == 0    # taken from opponent
    assert s.items[0][Item.CIGARETTES] == 0    # used immediately, not banked


def test_adrenaline_cannot_steal_adrenaline():
    s = controlled_state(shells="LB", current_player=0,
                         items0={Item.ADRENALINE: 1}, items1={Item.ADRENALINE: 1})
    assert not legal_actions(s)[Action.USE_ADRENALINE]


def test_adrenaline_masked_when_nothing_to_steal():
    s = controlled_state(shells="LB", current_player=0, items0={Item.ADRENALINE: 1})
    assert not legal_actions(s)[Action.USE_ADRENALINE]


def test_adrenaline_steal_handcuffs_cuffs_opponent():
    s = controlled_state(shells="LB", current_player=0,
                         items0={Item.ADRENALINE: 1}, items1={Item.HANDCUFFS: 1})
    step(s, Action.USE_ADRENALINE)
    assert s.cuffed[1]                          # stolen handcuffs cuff the opponent
    assert s.items[1][Item.HANDCUFFS] == 0


def test_inverter_self_shoot_combo_with_known_live():
    # Two lives left, agent holds an inverter. Combo: invert the (known) live into a blank,
    # shoot self safely to keep the turn, then land the remaining live on the opponent.
    s = controlled_state(shells="LL", charges=[2, 4], max_charges=4, current_player=0,
                         items0={Item.INVERTER: 1})
    assert s.known_current(0) == LIVE            # deduced: no blanks remain
    step(s, Action.USE_INVERTER)
    assert s.shells[0] == BLANK
    assert s.knowledge[0].current == BLANK        # agent KNOWS it flipped to blank
    assert (s.live_remaining, s.blank_remaining) == (1, 1)
    step(s, Action.SHOOT_SELF)                    # blank -> no damage, keep the turn
    assert s.charges == [2, 4]
    assert s.current_player == 0
    assert s.known_current(0) == LIVE             # the remaining shell is the live one
    step(s, Action.SHOOT_OPPONENT)                # land it on the opponent
    assert s.charges[1] == 3


def test_firing_a_live_leaks_the_count_to_the_opponent():
    # Information dynamics: with two lives and no blanks, shooting one live at the Dealer
    # makes the last shell publicly known to be live, which the Dealer then exploits.
    from buckshot import HeuristicDealer
    s = controlled_state(shells="LL", charges=[4, 4], max_charges=4, current_player=0)
    step(s, Action.SHOOT_OPPONENT)                # fire a live; turn passes to the Dealer
    assert s.current_player == 1
    assert (s.live_remaining, s.blank_remaining) == (1, 0)
    assert s.known_current(1) == LIVE             # Dealer deduces the last shell (public)
    assert HeuristicDealer().choose_action(s) == Action.SHOOT_OPPONENT  # and uses it on us


def test_knowledge_shifts_down_when_chamber_advances():
    s = controlled_state(shells="BLL", current_player=0)
    s.knowledge[0].current = BLANK
    s.knowledge[0].future = {1: LIVE, 2: LIVE}
    step(s, Action.SHOOT_SELF)                  # blank -> keep turn, chamber advances
    assert s.knowledge[0].current == LIVE       # old offset 1 becomes current
    assert s.knowledge[0].future == {1: LIVE}   # old offset 2 shifts to 1
