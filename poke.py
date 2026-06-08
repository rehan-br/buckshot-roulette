"""Minimal actuation probe: move to a SCREEN coord, click, capture before/after (raw).
Usage: python poke.py <screen_x> <screen_y> [monitor_index]
Used to confirm the game accepts synthetic clicks and to see what a click does."""
import sys
import time

import cv2
import mss
import numpy as np
from pynput.mouse import Button, Controller

sx, sy = int(sys.argv[1]), int(sys.argv[2])
mon_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 2


def grab():
    with mss.MSS() as sct:
        mon = sct.monitors[mon_idx]
        return cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)


cv2.imwrite("captures/before.png", grab())
m = Controller()
m.position = (sx, sy)
time.sleep(0.3)
print("cursor set to", m.position, "(requested", (sx, sy), ")")
m.click(Button.left, 1)
time.sleep(1.0)
cv2.imwrite("captures/after.png", grab())
print("clicked; saved captures/before.png + captures/after.png")
