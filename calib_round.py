"""One-shot calibration pass (run during the item-collection phase):
1) focus the game, 2) autonomously collect the items, 3) densely capture the
collection->reveal->turn transition so we catch the 'X live / Y blank' ground truth
and the turn-state frames. Saves changed frames to captures/seq_*.png for analysis."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import cv2
import mss
import numpy as np
from pynput.mouse import Button, Controller

from buckshot import live_calibration as C
from buckshot.gamelog import GameLog

import autoplay  # reuse grab / collect_items / briefcase_present

m = Controller()
os.makedirs("captures", exist_ok=True)


def focus_click():
    # click an empty table spot to ensure the game window has focus (harmless: no collider)
    sx, sy = C.to_screen((300, 650))
    m.position = (sx, sy)
    time.sleep(0.3)
    m.click(Button.left, 1)
    time.sleep(0.5)


with GameLog(game_id="calib") as log, mss.MSS() as sct:
    focus_click()
    if autoplay.briefcase_present(autoplay.grab(sct)):
        print("item phase detected -> collecting")
        autoplay.collect_items(sct, log)
    else:
        print("WARNING: briefcase not detected; capturing anyway")

    # dense capture of the reveal/turn transition
    last = None
    saved = 0
    i = 0
    t_end = time.time() + 8.0
    while time.time() < t_end and saved < 24:
        img = autoplay.grab(sct)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ch = 999.0 if last is None else float(np.abs(g.astype(int) - last).mean())
        last = g
        if ch > 5.0:
            p = f"captures/seq_{i:03d}.png"
            cv2.imwrite(p, img)
            saved += 1
            print(f"frame {i:3d} change={ch:5.1f} -> {p}")
        i += 1
    print(f"done: scanned {i} frames, saved {saved} changed frames; log {log.path}")
