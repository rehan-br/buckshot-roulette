"""Auto-located screen targets for the live game (Double or Nothing, maximized on a
1920x1080 monitor). Coordinates are in CAPTURED-IMAGE space for `mss` monitor index 2;
add SCREEN_OFFSET to get absolute screen coords for pynput clicks.

These were located from captured frames (not hand-marked) and CONFIRMED by clicks
actually registering in-game (✓), except where noted. The camera is fixed, so positions
are constant across rounds. Re-locate if the window/monitor/resolution changes.

Interaction model (from the controls research): single left-clicks; aim at a 3D object's
screen centroid; clicks are dropped during animations, so wait for the cursor to return
and confirm each state change. The YOU/DEALER prompts exist only AFTER the gun is grabbed.
"""
from __future__ import annotations

MONITOR_INDEX = 2
SCREEN_OFFSET = (-1920, 0)  # screen_x = -1920 + image_x  (game is on the left monitor)


def to_screen(image_xy: tuple[int, int]) -> tuple[int, int]:
    return (SCREEN_OFFSET[0] + image_xy[0], SCREEN_OFFSET[1] + image_xy[1])


# --- click targets (image coords) ---
BRIEFCASE = (944, 554)            # ✓ grab works
GUN = (944, 400)                  # ✓ pickup works (receiver)
SHOOT_DEALER = (816, 222)         # ✓ fires at dealer (prompt only visible w/ gun up)
SHOOT_SELF = (816, 819)           # located; not yet clicked

# 8 item slots flank the briefcase (left 2x2 + right 2x2). Also the click target to USE
# an item that is resting in that slot. (520,520) ✓ confirmed; others used in collection.
SLOTS = [
    (520, 520), (655, 520), (520, 675), (655, 675),   # left 2x2
    (1265, 520), (1400, 520), (1265, 675), (1400, 675),  # right 2x2
]

# --- perception regions (image coords: x, y, w, h) ---
CHARGE_MONITOR = (1444, 210, 101, 101)  # green digital health display (located via colour seg)
SHELL_TRAY = (1130, 275, 260, 45)       # horizontal strip showing loaded shells (approx)
CENTER_BAND = (540, 130, 840, 750)      # where the briefcase/gun sit (for phase cues)

# --- timing (seconds) — generous; prefer confirming state over fixed waits ---
W_GRAB = 1.1      # briefcase grab lerp
W_PLACE = 1.1     # slot placement lerp
W_SHOT = 1.8      # shot + camera settle
W_ITEM = 1.5      # generic item-use animation (some items longer; see research spec)
