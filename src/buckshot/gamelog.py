"""Per-game logging for live play, built for REVIEW + ground-truth cross-check.

One JSONL file per game under `logs/` (gitignored). Each line is a timestamped event:
phase changes, the agent's PERCEIVED/believed state, the game's ACTUAL on-screen values
(ground truth: the load reveal counts, charge monitor, item tooltips, peek reveals),
chosen actions, and any discrepancies between believed vs actual. Ground-truth source
crops are saved to `logs/crops/` and referenced by path, so we can eyeball whether
perception was right even where OCR is shaky.

The runtime (autoplay) does NOT save every frame — only these sparse ground-truth crops
plus the JSONL. (`save_crop` lazily imports cv2 so the logger itself stays dependency-light
and unit-testable.)
"""
from __future__ import annotations

import json
import os
import time


class GameLog:
    def __init__(self, logdir: str = "logs", game_id: str | None = None, clock=time.time):
        self.dir = logdir
        self.crop_dir = os.path.join(logdir, "crops")
        os.makedirs(self.crop_dir, exist_ok=True)
        self._clock = clock
        self.t0 = clock()
        self.game_id = game_id or f"game_{int(self.t0)}"
        self.path = os.path.join(logdir, f"{self.game_id}.jsonl")
        self._f = open(self.path, "a", encoding="utf-8")
        self.discrepancies = 0
        self._write("game_start", game_id=self.game_id)

    # --- core ---------------------------------------------------------------- #
    def _write(self, kind: str, **data) -> None:
        rec = {"t": round(self._clock() - self.t0, 3), "kind": kind, **data}
        self._f.write(json.dumps(rec, default=_jsonable) + "\n")
        self._f.flush()

    # --- typed events -------------------------------------------------------- #
    def phase(self, phase: str, **extra) -> None:
        self._write("phase", phase=phase, **extra)

    def perceived(self, **state) -> None:
        """The agent's BELIEVED state this decision (counts, charges, items, knowledge)."""
        self._write("perceived", **state)

    def ground_truth(self, label: str, value, crop: str | None = None) -> None:
        """An ACTUAL value the game displayed (authoritative), optionally with a saved crop."""
        self._write("ground_truth", label=label, value=value, crop=crop)

    def action(self, action, desc: str = "", **extra) -> None:
        self._write("action", action=action, desc=desc, **extra)

    def discrepancy(self, field: str, believed, actual, crop: str | None = None) -> None:
        """Believed != actual — the key signal that perception/tracking drifted."""
        self.discrepancies += 1
        self._write("discrepancy", field=field, believed=believed, actual=actual, crop=crop)

    def cross_check(self, field: str, believed, actual, crop: str | None = None) -> bool:
        """Log a believed-vs-actual comparison; record a discrepancy if they differ.
        Returns True if they match."""
        ok = believed == actual
        if ok:
            self._write("cross_check_ok", field=field, value=actual, crop=crop)
        else:
            self.discrepancy(field, believed, actual, crop)
        return ok

    def note(self, msg: str, **extra) -> None:
        self._write("note", msg=msg, **extra)

    def result(self, winner, **extra) -> None:
        self._write("result", winner=winner, discrepancies=self.discrepancies, **extra)

    # --- ground-truth crop saving (lazy cv2) -------------------------------- #
    def save_crop(self, label: str, image) -> str:
        import cv2
        ts = round(self._clock() - self.t0, 3)
        path = os.path.join(self.crop_dir, f"{self.game_id}_{label}_{ts}.png")
        cv2.imwrite(path, image)
        return path

    def close(self) -> None:
        self._write("game_end")
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _jsonable(o):
    try:
        return int(o)
    except (TypeError, ValueError):
        return str(o)
