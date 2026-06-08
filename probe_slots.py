"""Empirically find an item SLOT: click candidates flanking the briefcase and detect
when the held item leaves the hand region (= placed). Stops at the first success.
Never clicks the briefcase center. Safe: invalid clicks are dropped by the game."""
import time

import cv2
import mss
import numpy as np
from pynput.mouse import Button, Controller

MON = 2
OFFX, OFFY = -1920, 0  # mon2 screen offset
# Region where the lifted item sits in-hand (image coords) — diffed to detect placement.
HAND = (820, 250, 1120, 660)  # x0,y0,x1,y1

# Candidate slot centers (image coords): left 2x2 + right 2x2, flanking the briefcase.
CANDS = [
    (520, 520), (655, 520), (520, 675), (655, 675),     # left grid
    (1265, 520), (1400, 520), (1265, 675), (1400, 675),  # right grid
]


def grab():
    with mss.MSS() as sct:
        return cv2.cvtColor(np.array(sct.grab(sct.monitors[MON])), cv2.COLOR_BGRA2BGR)


def hand_crop(img):
    x0, y0, x1, y1 = HAND
    return cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)


m = Controller()
base = grab()
base_hand = hand_crop(base)
print("baseline captured (item in hand)")
for (ix, iy) in CANDS:
    m.position = (OFFX + ix, OFFY + iy)
    time.sleep(0.25)
    m.click(Button.left, 1)
    time.sleep(1.1)
    after = grab()
    diff = float(np.abs(hand_crop(after) - base_hand).mean())
    print(f"clicked image=({ix},{iy}) screen=({OFFX+ix},{OFFY+iy})  hand-region diff={diff:.1f}")
    if diff > 18.0:  # the held item visibly left the hand -> placed
        cv2.imwrite("captures/placed.png", after)
        print(f"PLACED -> slot near image=({ix},{iy}); saved captures/placed.png")
        break
else:
    cv2.imwrite("captures/probe_end.png", grab())
    print("no placement detected; saved captures/probe_end.png for inspection")
