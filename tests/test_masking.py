"""Spec §5 — action masking: illegal vs wasteful, and the always-legal shots."""
from buckshot import NUM_ACTIONS, Action, Item, ShellType, legal_actions
from buckshot.testkit import controlled_state


def test_unowned_items_are_masked():
    s = controlled_state(shells="LB", current_player=0)   # no items
    mask = legal_actions(s)
    assert mask[Action.SHOOT_SELF] and mask[Action.SHOOT_OPPONENT]
    for a in range(2, NUM_ACTIONS):
        assert not mask[a]


def test_shots_are_always_legal():
    s = controlled_state(shells="L", current_player=0)
    mask = legal_actions(s)
    assert mask[Action.SHOOT_SELF] and mask[Action.SHOOT_OPPONENT]


def test_mask_is_never_all_false():
    s = controlled_state(shells="L", current_player=0)
    assert any(legal_actions(s))


def test_handcuffs_masked_when_opponent_already_cuffed():
    s = controlled_state(shells="LB", current_player=0, items0={Item.HANDCUFFS: 1})
    s.cuffed[1] = True
    assert not legal_actions(s)[Action.USE_HANDCUFFS]


def test_burner_phone_masked_with_one_or_zero_noncurrent_shells():
    s = controlled_state(shells="L", current_player=0, items0={Item.BURNER_PHONE: 1})
    assert not legal_actions(s)[Action.USE_BURNER_PHONE]
    s2 = controlled_state(shells="LB", current_player=0, items0={Item.BURNER_PHONE: 1})
    assert legal_actions(s2)[Action.USE_BURNER_PHONE]


def test_cigarettes_wasteful_at_full_health():
    s = controlled_state(shells="LB", charges=[2, 2], max_charges=2, items0={Item.CIGARETTES: 1})
    assert not legal_actions(s)[Action.USE_CIGARETTES]
    s2 = controlled_state(shells="LB", charges=[2, 2], max_charges=2,
                          items0={Item.CIGARETTES: 1}, mask_wasteful=False)
    assert legal_actions(s2)[Action.USE_CIGARETTES]   # still game-legal, just wasteful


def test_saw_wasteful_when_already_active():
    s = controlled_state(shells="LB", items0={Item.HAND_SAW: 2})
    s.saw_active = True
    assert not legal_actions(s)[Action.USE_HAND_SAW]
    s2 = controlled_state(shells="LB", items0={Item.HAND_SAW: 2}, mask_wasteful=False)
    s2.saw_active = True
    assert legal_actions(s2)[Action.USE_HAND_SAW]


def test_magnify_wasteful_when_shell_already_known():
    s = controlled_state(shells="LB", items0={Item.MAGNIFYING_GLASS: 2})
    s.knowledge[0].current = ShellType.LIVE
    assert not legal_actions(s)[Action.USE_MAGNIFYING_GLASS]


def test_magnify_wasteful_on_last_shell():
    # The last shell's type is deducible from public counts -> peeking is pointless.
    s = controlled_state(shells="L", items0={Item.MAGNIFYING_GLASS: 1})
    assert not legal_actions(s)[Action.USE_MAGNIFYING_GLASS]


def test_expired_medicine_wasteful_at_full_health():
    s = controlled_state(shells="LB", charges=[2, 2], max_charges=2, items0={Item.EXPIRED_MEDICINE: 1})
    assert not legal_actions(s)[Action.USE_EXPIRED_MEDICINE]
    s2 = controlled_state(shells="LB", charges=[2, 2], max_charges=2,
                          items0={Item.EXPIRED_MEDICINE: 1}, mask_wasteful=False)
    assert legal_actions(s2)[Action.USE_EXPIRED_MEDICINE]


def test_beer_and_inverter_always_legal_when_owned():
    s = controlled_state(shells="LB", items0={Item.BEER: 1, Item.INVERTER: 1})
    mask = legal_actions(s)
    assert mask[Action.USE_BEER] and mask[Action.USE_INVERTER]
