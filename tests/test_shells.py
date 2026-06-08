"""Spec §3 — shells: load guarantees, counts, beer, and reload."""
from buckshot import Action, GameConfig, Item, ShellType, new_round, step
from buckshot.testkit import controlled_state, set_shells

LIVE, BLANK = ShellType.LIVE, ShellType.BLANK


def test_load_always_has_at_least_one_live_and_one_blank():
    cfg = GameConfig()
    for seed in range(500):
        s = new_round(config=cfg, seed=seed)
        assert s.live_remaining >= 1
        assert s.blank_remaining >= 1
        assert cfg.shells_min <= s.total_remaining <= cfg.shells_max
        assert s.live_remaining + s.blank_remaining == s.total_remaining


def test_counts_decrement_on_shot():
    s = controlled_state(shells="LBLB", charges=4)
    live0, blank0 = s.live_remaining, s.blank_remaining
    step(s, Action.SHOOT_OPPONENT)        # fires the chambered LIVE
    assert s.live_remaining == live0 - 1
    assert s.blank_remaining == blank0
    assert s.total_remaining == 3


def test_reload_when_magazine_empties():
    s = controlled_state(shells="B", charges=3, current_player=0)
    set0 = s.set_index
    step(s, Action.SHOOT_SELF)            # only shell consumed -> empty -> reload
    assert s.set_index == set0 + 1
    assert s.total_remaining >= 2         # a fresh load was racked
    assert s.live_remaining >= 1 and s.blank_remaining >= 1


def test_beer_ejects_current_shell_and_advances():
    s = controlled_state(shells="LB", charges=3, current_player=0, items0={Item.BEER: 1})
    step(s, Action.USE_BEER)              # ejects the chambered LIVE without firing
    assert (s.live_remaining, s.blank_remaining) == (0, 1)
    assert s.total_remaining == 1
    assert s.current_player == 0          # item use keeps the turn
    assert s.charges == [3, 3]            # no damage from ejecting


def test_beer_emptying_magazine_triggers_reload():
    s = controlled_state(shells="L", charges=3, current_player=0, items0={Item.BEER: 1})
    set0 = s.set_index
    step(s, Action.USE_BEER)
    assert s.set_index == set0 + 1
    assert s.total_remaining >= 2


def test_reload_resets_to_player_and_clears_cuffs_single_player():
    # Default config models single-player: a reload hands the first turn back to seat 0
    # and clears handcuffs, even when the dealer (seat 1) emptied the gun.
    s = controlled_state(shells="B", charges=3, current_player=1)
    s.cuffed = [True, True]
    step(s, Action.SHOOT_SELF)          # seat 1 self-blank keeps turn; magazine empties -> reload
    assert s.set_index >= 2
    assert s.current_player == 0         # reset to the player
    assert s.cuffed == [False, False]    # cuffs cleared on the re-rack


def test_reload_continues_turn_when_reset_disabled():
    cfg = GameConfig(enable_items=False, first_player_each_set=None)
    s = new_round(config=cfg, seed=0, max_charges=3, first_player=1)
    set_shells(s, "B")
    s.charges = [3, 3]
    step(s, Action.SHOOT_SELF)          # self-blank keeps turn; reload with no reset
    assert s.current_player == 1


def test_total_remaining_tracks_shell_list():
    s = controlled_state(shells="LBLBL", charges=5)
    assert s.total_remaining == 5
    step(s, Action.SHOOT_OPPONENT)
    assert s.total_remaining == 4
