"""Live autonomous controller — the real-time loop (NO LLM inside).

Modes:
  python autoplay.py --watch --seconds 30     # perceive + LOG in real time, save ground-
                                              #   truth crops, NO clicks (safe; validates
                                              #   perception + capture against actual values)
  python autoplay.py --play                   # also act: collect items, run the policy, shoot

Per-game JSONL log under logs/ (+ ground-truth crops under logs/crops/) for review and
believed-vs-actual cross-check. Runs in-memory; the only disk writes are the log + sparse
ground-truth crops (per the no-per-frame-saving rule).

Perception reliability: phase cues (briefcase / brightness) and the actuation primitives
are solid; reading exact charges/shell-counts off the dark 3D UI is the iterative part, so
those are saved as ground-truth CROPS (human-verifiable) alongside best-effort values, and
believed-vs-actual is cross-checked in the log.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import cv2
import numpy as np
from pynput.mouse import Button, Controller

from buckshot import live_calibration as C
from buckshot.gamelog import GameLog

mouse = Controller()


def grab(sct):
    return cv2.cvtColor(np.array(sct.grab(sct.monitors[C.MONITOR_INDEX])), cv2.COLOR_BGRA2BGR)


def crop(img, rect):
    x, y, w, h = rect
    return img[y:y + h, x:x + w]


def click_image(ix, iy, settle=0.9):
    sx, sy = C.to_screen((ix, iy))
    mouse.position = (sx, sy)
    time.sleep(0.22)
    mouse.click(Button.left, 1)
    time.sleep(settle)


# --- perception (best-effort; crops saved as ground truth) ------------------- #
def briefcase_present(img) -> bool:
    g = cv2.cvtColor(crop(img, C.CENTER_BAND), cv2.COLOR_BGR2GRAY)
    return int((g < 30).sum()) > 25000


def detect_phase(img) -> str:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.mean() < 12:
        return "transition"
    if briefcase_present(img):
        return "item_box"
    return "play"  # your-turn vs dealer-turn split is a TODO (needs cursor/desk-UI cue)


def green_charge_level(img):
    """Best-effort charge read: count lit green pixels in the monitor region. The CROP is
    the authoritative ground truth (saved); this number is a proxy to be calibrated."""
    x, y, w, h = C.CHARGE_MONITOR
    region = img[y:y + h, x:x + w]
    B, G, R = region[:, :, 0].astype(int), region[:, :, 1].astype(int), region[:, :, 2].astype(int)
    lit = int(((G > 70) & (G > R + 25) & (G > B + 25)).sum())
    return lit


# --- modes ------------------------------------------------------------------- #
def watch(args, log: GameLog):
    """Real-time perceive + log, no clicks. Logs a phase timeline and saves ground-truth
    crops (charge monitor, shell tray) when the phase changes — so we can confirm the
    actual values frame-by-frame."""
    import mss
    last_phase = None
    last_gray = None
    frames = 0
    t_end = time.time() + args.seconds
    with mss.MSS() as sct:
        while time.time() < t_end:
            img = grab(sct)
            frames += 1
            phase = detect_phase(img)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            change = 0.0 if last_gray is None else float(np.abs(g.astype(int) - last_gray).mean())
            last_gray = g
            if phase != last_phase or change > 12:
                charge_crop = log.save_crop("charge", crop(img, C.CHARGE_MONITOR))
                shell_crop = log.save_crop("shells", crop(img, C.SHELL_TRAY))
                log.phase(phase, change=round(change, 1), charge_lit=green_charge_level(img),
                          charge_crop=charge_crop, shell_crop=shell_crop)
                last_phase = phase
            time.sleep(max(0.0, 1.0 / args.fps - 0.0))
    log.note("watch_done", frames=frames, seconds=args.seconds, fps=round(frames / args.seconds, 1))
    print(f"watched {frames} frames over {args.seconds}s (~{frames / args.seconds:.1f} fps); log: {log.path}")


# Candidate placement points: the real slots aren't all where first guessed, so we sweep
# a spread across the player's left+right halves (avoiding the briefcase center) and rely
# on the reliable "briefcase gone" signal to know the round started.
_PLACE_CANDS = [
    (520, 520), (470, 600), (590, 560), (460, 470), (600, 640),       # left
    (1265, 520), (1320, 600), (1410, 555), (1430, 470), (1300, 640),  # right
]


def collect_items(sct, log: GameLog):
    """Robust autonomous item collection: grab -> sweep candidate slots -> repeat until the
    briefcase is gone (round started). Checks after every click so it never clicks into a
    started round."""
    iters = 0
    while iters < 12 and briefcase_present(grab(sct)):
        iters += 1
        click_image(*C.BRIEFCASE, settle=C.W_GRAB)        # grab (no-op if hand full)
        for (cx, cy) in _PLACE_CANDS:
            if not briefcase_present(grab(sct)):
                break
            click_image(cx, cy, settle=0.7)
        log.action("collect_pass", desc=f"iter {iters}", briefcase=briefcase_present(grab(sct)))
    log.phase("item_collection_done", iters=iters)


def catch_reveal(sct, log: GameLog, seconds: float = 5.0):
    """IN-PROCESS dense scan of the load-reveal window (no gap after collection). Saves the
    most-changed frame as the 'X live/Y blank' ground-truth crop for shell calibration."""
    last = None
    best = (0.0, None)
    t_end = time.time() + seconds
    while time.time() < t_end:
        img = grab(sct)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ch = 0.0 if last is None else float(np.abs(g.astype(int) - last).mean())
        last = g
        if ch > best[0]:
            best = (ch, img)
    if best[1] is not None:
        path = log.save_crop("reveal_full", best[1])
        log.ground_truth("load_reveal_frame", f"max_change={best[0]:.1f}", crop=path)
        log.note("caught reveal window", crop=path)


def shoot(target_self: bool, log: GameLog):
    click_image(*C.GUN, settle=1.0)  # raise the gun (prompts appear)
    tgt = C.SHOOT_SELF if target_self else C.SHOOT_DEALER
    click_image(*tgt, settle=C.W_SHOT)
    log.action("shoot_self" if target_self else "shoot_dealer", desc="fired")


def play(args, log: GameLog):
    """Best-effort autonomous play. Collects items, then on each 'play' phase logs the
    perceived state + ground-truth crops and takes a (currently safe-default) shot. The
    policy-driven item use + shell-aware targeting is wired here as perception improves."""
    import mss
    with mss.MSS() as sct:
        steps = 0
        while steps < args.max_steps:
            img = grab(sct)
            phase = detect_phase(img)
            if phase == "item_box":
                log.phase("item_box")
                collect_items(sct, log)
                catch_reveal(sct, log)  # in-process: no gap, catches the shell reveal
            elif phase == "play":
                # ground truth for cross-check
                log.ground_truth("charge_monitor", green_charge_level(img),
                                 crop=log.save_crop("charge", crop(img, C.CHARGE_MONITOR)))
                log.ground_truth("shell_tray", None,
                                 crop=log.save_crop("shells", crop(img, C.SHELL_TRAY)))
                # TODO(perception): build a real GameState (charges/shells/items) and call
                # ModelPolicy. Until shell perception is reliable, use the uninformed-safe
                # default: shoot the dealer (can never cost us a charge).
                log.perceived(note="shell/charge values not yet reliably parsed; safe default")
                shoot(target_self=False, log=log)
                time.sleep(3.0)  # let the dealer take its turn before we look again
            else:
                log.phase(phase)
            time.sleep(0.5)
            steps += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true", help="perceive + log only, NO clicks")
    ap.add_argument("--play", action="store_true", help="act: collect + shoot")
    ap.add_argument("--seconds", type=float, default=20.0, help="watch duration")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--model", type=str, default="models/maskppo_dealer")
    args = ap.parse_args()

    with GameLog() as log:
        if args.play:
            play(args, log)
        else:
            watch(args, log)


if __name__ == "__main__":
    main()
