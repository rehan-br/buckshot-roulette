"""Spec §4 — the fixed-length observation contract."""
import numpy as np

from buckshot import (
    OBS_DIM,
    OBS_FIELDS,
    Action,
    Item,
    encode_observation,
    encode_observation_dict,
    step,
)
from buckshot.testkit import controlled_state


def test_obs_dim_and_dtype():
    s = controlled_state(shells="LB")
    v = encode_observation(s)
    assert v.shape == (OBS_DIM,)
    assert v.dtype == np.float32
    assert len(OBS_FIELDS) == OBS_DIM


def test_obs_core_fields():
    s = controlled_state(shells="LLB", charges=[2, 3], max_charges=4, current_player=0)
    d = encode_observation_dict(s)
    assert abs(d["p_live"] - 2 / 3) < 1e-6
    assert d["live_remaining"] == 2
    assert d["blank_remaining"] == 1
    assert d["total_remaining"] == 3
    assert d["my_charges"] == 2
    assert d["opp_charges"] == 3
    assert d["max_charges"] == 4


def test_obs_perspective_swaps_with_current_player():
    s = controlled_state(shells="LB", charges=[1, 3], max_charges=4, current_player=0)
    d0 = encode_observation_dict(s)
    assert d0["my_charges"] == 1 and d0["opp_charges"] == 3
    s.current_player = 1
    d1 = encode_observation_dict(s)
    assert d1["my_charges"] == 3 and d1["opp_charges"] == 1


def test_obs_items_reflected_per_player():
    s = controlled_state(shells="LB", current_player=0,
                         items0={Item.BEER: 2}, items1={Item.HANDCUFFS: 1})
    d = encode_observation_dict(s)
    assert d[f"my_item_{int(Item.BEER)}"] == 2
    assert d[f"opp_item_{int(Item.HANDCUFFS)}"] == 1


def test_obs_current_known_after_peek():
    s = controlled_state(shells="LB", current_player=0, items0={Item.MAGNIFYING_GLASS: 1})
    d0 = encode_observation_dict(s)
    assert d0["current_known_live"] == 0 and d0["current_known_blank"] == 0
    step(s, Action.USE_MAGNIFYING_GLASS)
    d1 = encode_observation_dict(s)
    assert d1["current_known_live"] == 1 and d1["current_known_blank"] == 0


def test_obs_future_buffer_after_burner():
    s = controlled_state(shells="LBLB", current_player=0, items0={Item.BURNER_PHONE: 1}, seed=5)
    step(s, Action.USE_BURNER_PHONE)
    d = encode_observation_dict(s)
    present = sum(d[f"future_{i}_present"] for i in range(8))
    assert present == 1


def test_obs_last_shell_is_known_via_counts():
    s = controlled_state(shells="L", current_player=0)
    d = encode_observation_dict(s)
    assert d["current_known_live"] == 1   # deducible from counts on the last shell
