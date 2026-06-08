"""Live runner: capture the game -> perceive -> (model) -> click (spec §6/§7/§9).

This is the see+click loop. It runs in three escalating modes so we bring it up safely:

  python live.py --list-monitors                 # show monitors + brightness (find the game)
  python live.py --monitor 2 --dry-run --once    # grab one frame, draw the perceived HUD,
                                                 #   save captures/overlay.png  (NO clicks)
  python live.py --monitor 2 --dry-run           # same, looping, so you can watch perception
  python live.py --monitor 2 --act               # ENABLE CLICKS (only after calibration!)

IMPORTANT: perception must be calibrated to the real UI first (region rects + item icon
templates + charge reading in buckshot/perception.py). Until then the parsed HUD is
garbage and --act is refused (no calibrated click targets). Never enable --act on an
uncalibrated build — it would misclick in your live game.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import cv2
import mss
import numpy as np

from buckshot.perception import (
    DEFAULT_CALIBRATION,
    MouseActuator,
    ScreenPerceiver,
    draw_debug_overlay,
    parse_frame,
)


def list_monitors():
    with mss.MSS() as sct:
        for i, mon in enumerate(sct.monitors):
            bgr = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            print(f"monitor[{i}] {mon.get('width')}x{mon.get('height')} "
                  f"primary={mon.get('is_primary')} mean_brightness={g.mean():.1f} "
                  f"nonblack={(g > 10).mean():.3f}")
    print("\nPick the monitor index that shows the GAME and pass it as --monitor N.")


def grab(monitor_index: int):
    with mss.MSS() as sct:
        mon = sct.monitors[monitor_index]
        bgr = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    return bgr, mon


def dry_run(args):
    os.makedirs("captures", exist_ok=True)
    i = 0
    while True:
        img, mon = grab(args.monitor)
        state = parse_frame(img, DEFAULT_CALIBRATION, max_charges=args.max_charges)
        overlay = draw_debug_overlay(img, state)
        raw_path = os.path.abspath(f"captures/frame_{i:03d}.png")
        ov_path = os.path.abspath("captures/overlay.png")
        cv2.imwrite(raw_path, img)
        cv2.imwrite(ov_path, overlay)
        print(f"[{i}] {mon.get('width')}x{mon.get('height')}  "
              f"parsed: charges={state.charges} live={state.live_remaining} "
              f"blank={state.blank_remaining} items0={state.items[0]} -> {ov_path}")
        print("    (parsed values are PLACEHOLDER until perception is calibrated)")
        i += 1
        if args.once:
            break
        time.sleep(args.interval)


def act_loop(args):
    from sb3_contrib import MaskablePPO

    from buckshot.agents import ModelPolicy
    from buckshot.control import Controller

    actuator = MouseActuator(action_points=None)  # <- must be calibrated
    if not actuator.action_points:
        print("REFUSING --act: MouseActuator has no calibrated click targets.\n"
              "Calibrate region rects, item templates, and action_points first "
              "(see buckshot/perception.py), verify with --dry-run, then retry.")
        sys.exit(2)

    with mss.MSS() as sct:
        mon = sct.monitors[args.monitor]
    perceiver = ScreenPerceiver(monitor=mon, max_charges=args.max_charges)
    policy = ModelPolicy(MaskablePPO.load(args.model))
    print("Starting in 4s — move the game to the foreground. Alt-Tab to abort.")
    time.sleep(4)
    Controller(perceiver, actuator, policy, agent_id=0).play_round()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-monitors", action="store_true")
    ap.add_argument("--monitor", type=int, default=2)
    ap.add_argument("--model", type=str, default="models/maskppo_dealer")
    ap.add_argument("--dry-run", action="store_true", help="perceive + overlay, NO clicks (default)")
    ap.add_argument("--act", action="store_true", help="ENABLE clicking (requires calibration)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-charges", type=int, default=4)
    args = ap.parse_args()

    if args.list_monitors:
        list_monitors()
    elif args.act:
        act_loop(args)
    else:
        dry_run(args)


if __name__ == "__main__":
    main()
