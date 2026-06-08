"""Robust item collection: grab from the briefcase, then sweep candidate slot points
(the real slots aren't all where I guessed), terminating the instant the briefcase is
gone (the reliable 'round started' signal). Checks after every click so it never clicks
into a started round. Places a stuck held item on the first sweep."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import cv2
import mss
import numpy as np
from pynput.mouse import Button, Controller

from buckshot import live_calibration as C

m = Controller()

# Candidate placement points (avoid the briefcase center x in [700,1250]). Spread across
# the player's left + right halves at a few rows to cover the real slot positions.
CANDS = [
    (520, 520), (470, 600), (590, 560), (460, 470), (600, 640),       # left
    (1265, 520), (1320, 600), (1410, 555), (1430, 470), (1300, 640),  # right
]


def grab(sct):
    return cv2.cvtColor(np.array(sct.grab(sct.monitors[C.MONITOR_INDEX])), cv2.COLOR_BGRA2BGR)


def briefcase_present(sct):
    g = cv2.cvtColor(grab(sct)[130:880, 540:1380], cv2.COLOR_BGR2GRAY)
    return int((g < 30).sum()) > 25000


def click(ix, iy, settle):
    sx, sy = C.to_screen((ix, iy))
    m.position = (sx, sy)
    time.sleep(0.2)
    m.click(Button.left, 1)
    time.sleep(settle)


with mss.MSS() as sct:
    # focus
    click(300, 680, 0.4)
    iters = 0
    while iters < 12 and briefcase_present(sct):
        iters += 1
        click(*C.BRIEFCASE, 1.0)              # grab (no-op if hand already full)
        for (cx, cy) in CANDS:
            if not briefcase_present(sct):
                break
            click(cx, cy, 0.7)                # try to place
        print(f"iter {iters}: briefcase_present={briefcase_present(sct)}")
    print("DONE; briefcase present =", briefcase_present(sct))
