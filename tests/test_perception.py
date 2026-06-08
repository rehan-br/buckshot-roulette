"""Spec §8 — the CV pipeline, verified by a synthetic frame -> state round-trip.

(The real ScreenPerceiver/MouseActuator need the live game to calibrate and are not
exercised here.) Skipped if OpenCV isn't installed.
"""
import pytest

pytest.importorskip("cv2")

from buckshot import NUM_ACTIONS, OBS_DIM, Item, encode_observation, legal_actions
from buckshot.perception import (
    DEFAULT_CALIBRATION,
    build_perceived_state,
    parse_frame,
    render_state_image,
)
from buckshot.testkit import controlled_state

CASES = [
    ("LB", [3, 3], 3, {Item.HAND_SAW: 1, Item.BEER: 2}, {Item.CIGARETTES: 1}),
    ("LLLB", [2, 4], 4, {Item.INVERTER: 1, Item.MAGNIFYING_GLASS: 1, Item.ADRENALINE: 1},
     {Item.HANDCUFFS: 2, Item.BURNER_PHONE: 1}),
    ("LLLLBBBB", [1, 3], 3, {Item.EXPIRED_MEDICINE: 1}, {}),
    ("LBB", [4, 4], 4, {},
     {it: 1 for it in Item}),  # all 8... actually 9 > 8 slots; trimmed below
]


def _state(shells, charges, mc, it0, it1):
    # Keep each inventory within the 8-slot grid.
    it1 = dict(list(it1.items())[:8])
    return controlled_state(shells=shells, charges=charges, max_charges=mc,
                            items0=it0, items1=it1)


@pytest.mark.parametrize("shells,charges,mc,it0,it1", CASES)
def test_synthetic_frame_roundtrips_to_state(shells, charges, mc, it0, it1):
    s = _state(shells, charges, mc, it0, it1)
    img = render_state_image(s, DEFAULT_CALIBRATION)
    p = parse_frame(img, DEFAULT_CALIBRATION, max_charges=mc)
    assert p.charges == s.charges, (p.charges, s.charges)
    assert (p.live_remaining, p.blank_remaining) == (s.live_remaining, s.blank_remaining)
    assert p.items[0] == s.items[0], ("p0 items", p.items[0], s.items[0])
    assert p.items[1] == s.items[1], ("p1 items", p.items[1], s.items[1])
    assert p.total_remaining == s.total_remaining


def test_perceived_state_yields_valid_obs_and_mask():
    s = _state("LLB", [2, 3], 4, {Item.HAND_SAW: 1}, {Item.CIGARETTES: 1})
    p = parse_frame(render_state_image(s), max_charges=4)
    obs = encode_observation(p, p.current_player)
    assert obs.shape == (OBS_DIM,)
    mask = legal_actions(p)
    assert len(mask) == NUM_ACTIONS
    assert mask[0] and mask[1]  # shots always legal


def test_build_perceived_state_deduces_known_shell():
    # All-live remaining => the chamber is deducibly live, no peek needed.
    p = build_perceived_state([3, 3], 4, live=2, blank=0, items=[[0] * 9, [0] * 9])
    from buckshot.types import ShellType
    assert p.known_current(0) == ShellType.LIVE
