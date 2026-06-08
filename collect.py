"""Autonomous ITEM-COLLECTION phase (in-memory; no per-frame saving).

Loop: click briefcase (lift an item to hand) -> click slots in order until one SLOT's
pixels change (the item now rests there) -> repeat until the briefcase is gone.

Detection is by SLOT-OCCUPANCY change (robust to the held item's appearance / the dark
briefcase interior). Occupied slots don't change on click, so they're skipped naturally;
a failed grab (spook/no-space) places nothing -> we wait+retry once, then end.
"""
import time

import cv2
import mss
import numpy as np
from pynput.mouse import Button, Controller

MON = 2
OFFX, OFFY = -1920, 0
BRIEFCASE = (944, 554)
SLOTS = [(520, 520), (655, 520), (520, 675), (655, 675),
         (1265, 520), (1400, 520), (1265, 675), (1400, 675)]
SLOT_R = 55
CENTER_BAND = (540, 130, 1380, 880)
SLOT_TH = 13.0
W_GRAB, W_PLACE, W_SPOOK = 1.1, 1.1, 3.0

m = Controller()


def grab_frame():
    with mss.MSS() as sct:
        return cv2.cvtColor(np.array(sct.grab(sct.monitors[MON])), cv2.COLOR_BGRA2BGR)


def slot_crop(img, cx, cy):
    return cv2.cvtColor(img[cy - SLOT_R:cy + SLOT_R, cx - SLOT_R:cx + SLOT_R],
                        cv2.COLOR_BGR2GRAY).astype(np.int16)


def briefcase_present(img):
    x0, y0, x1, y1 = CENTER_BAND
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return int((g < 30).sum()) > 25000


def click(ix, iy):
    m.position = (OFFX + ix, OFFY + iy)
    time.sleep(0.22)
    m.click(Button.left, 1)


def try_place(used):
    """Click each free slot until one visibly receives the held item. Returns slot idx or None."""
    for i, (sx, sy) in enumerate(SLOTS):
        if used[i]:
            continue
        before = slot_crop(grab_frame(), sx, sy)
        click(sx, sy)
        time.sleep(W_PLACE)
        after = slot_crop(grab_frame(), sx, sy)
        if float(np.abs(after - before).mean()) > SLOT_TH:
            return i
    return None


def collect():
    used = [False] * len(SLOTS)
    placed = 0
    for loop in range(8):
        if not briefcase_present(grab_frame()):
            print("briefcase gone -> item phase ended")
            break
        click(*BRIEFCASE)               # lift an item (no-op if hand already full)
        time.sleep(W_GRAB)
        idx = try_place(used)
        if idx is None:                 # grab produced nothing -> wait (spook) + retry once
            print(f"[{loop}] nothing placed; waiting then retrying grab")
            time.sleep(W_SPOOK)
            click(*BRIEFCASE)
            time.sleep(W_GRAB)
            idx = try_place(used)
            if idx is None:
                print("still nothing -> ending collection")
                break
        used[idx] = True
        placed += 1
        sx, sy = SLOTS[idx]
        print(f"[{loop}] placed item #{placed} in slot {idx} image=({sx},{sy})")
    print(f"DONE: placed {placed} items; slots used = {used}")


if __name__ == "__main__":
    collect()
