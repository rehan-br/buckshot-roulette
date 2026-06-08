"""Perception scaffold: screen frame -> GameState (spec §8).

The CV PIPELINE (region crop -> classify charges/shells/items) is real OpenCV code and
is unit-tested via a synthetic frame round-trip (`render_state_image` -> `parse_frame`),
since the actual game isn't available here to calibrate against. The synthetic encoding
also documents what each region must contain:
  - charges  : bright pips on a dark field, counted by connected components
  - shells   : a tray of boxes, WHITE = live, GREY = blank (color-blind mode, spec §3/§8)
  - items    : a slot grid; each item type has a distinct swatch (a stand-in for real
               icon template-matching, which is what `parse_item_grid` is swapped to for
               the real game)

The REAL classes (`ScreenPerceiver` via `mss`, `MouseActuator` via `pynput`) plug into
the `Perceiver`/`Actuator` protocols in `control.py`. They need the live game to
calibrate regions/templates and verify, so they are structured but marked calibration-
pending — DO NOT trust their output until calibrated against real frames.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import GameConfig
from .state import GameState, Knowledge
from .types import NUM_ITEMS, Item, ShellType, other

# --- synthetic encoding constants (also the contract for what regions should show) --- #
BACKGROUND = (20, 20, 20)
LIVE_BGR = (245, 245, 245)   # white = live (color-blind convention)
BLANK_BGR = (95, 95, 95)     # grey = blank
# A distinct swatch per item (BGR); stand-in for real icon templates.
ITEM_COLORS = [
    (40, 40, 220),   # 0 cigarettes  (red)
    (40, 140, 240),  # 1 hand saw    (orange)
    (40, 220, 220),  # 2 magnifying  (yellow)
    (40, 200, 40),   # 3 beer        (green)
    (220, 200, 40),  # 4 handcuffs   (cyan)
    (220, 80, 40),   # 5 adrenaline  (blue)
    (200, 40, 200),  # 6 burner      (magenta)
    (120, 40, 220),  # 7 medicine    (pink)
    (200, 200, 200), # 8 inverter    (light grey)
]
_ITEM_MATCH_THRESHOLD = 85.0


@dataclass(frozen=True)
class Rect:
    """A region as fractions of the captured frame (x, y, w, h in [0,1])."""
    x: float
    y: float
    w: float
    h: float

    def crop(self, img: np.ndarray) -> np.ndarray:
        H, W = img.shape[:2]
        x0, y0 = int(self.x * W), int(self.y * H)
        x1, y1 = int((self.x + self.w) * W), int((self.y + self.h) * H)
        return img[y0:y1, x0:x1]


@dataclass(frozen=True)
class Calibration:
    """Relative regions of the game frame. Defaults are a synthetic layout; for the real
    game these MUST be re-measured against the actual window (spec §8 calibration step)."""
    charges_p0: Rect = Rect(0.05, 0.80, 0.40, 0.12)
    charges_p1: Rect = Rect(0.55, 0.80, 0.40, 0.12)
    shells: Rect = Rect(0.20, 0.05, 0.60, 0.15)
    items_p0: Rect = Rect(0.05, 0.30, 0.40, 0.35)
    items_p1: Rect = Rect(0.55, 0.30, 0.40, 0.35)
    item_rows: int = 2
    item_cols: int = 4  # 8 slots


DEFAULT_CALIBRATION = Calibration()


# --------------------------------------------------------------------------- #
# Parsing (real OpenCV ops; reused by the synthetic test and the real perceiver)
# --------------------------------------------------------------------------- #
def parse_charges(region: np.ndarray) -> int:
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    mask = (gray > 128).astype(np.uint8)
    count, _ = cv2.connectedComponents(mask)
    return max(0, count - 1)  # minus the background component


def parse_shells(region: np.ndarray) -> tuple[int, int]:
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    mask = (gray > 40).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    live = blank = 0
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 9:  # ignore speckle
            continue
        mean = gray[labels == i].mean()
        if mean > 170:
            live += 1
        else:
            blank += 1
    return live, blank


def _nearest_item(color: np.ndarray) -> int | None:
    bg = np.array(BACKGROUND, dtype=float)
    if np.linalg.norm(color - bg) < _ITEM_MATCH_THRESHOLD:
        return None  # empty slot
    best, best_d = None, 1e9
    for it, ic in enumerate(ITEM_COLORS):
        d = float(np.linalg.norm(color - np.array(ic, dtype=float)))
        if d < best_d:
            best, best_d = it, d
    return best if best_d < _ITEM_MATCH_THRESHOLD else None


def parse_item_grid(region: np.ndarray, rows: int, cols: int) -> list[int]:
    counts = [0] * NUM_ITEMS
    H, W = region.shape[:2]
    ch, cw = H // rows, W // cols
    for r in range(rows):
        for c in range(cols):
            cell = region[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            mean = cell.reshape(-1, 3).mean(axis=0)
            it = _nearest_item(mean)
            if it is not None:
                counts[it] += 1
    return counts


def build_perceived_state(
    charges: list[int],
    max_charges: int,
    live: int,
    blank: int,
    items: list[list[int]],
    current_player: int = 0,
    saw_active: bool = False,
    cuffed: list[bool] | None = None,
    knowledge: list[Knowledge] | None = None,
    config: GameConfig | None = None,
) -> GameState:
    """Assemble an observation-only GameState from perceived public fields. The shell
    list is a placeholder of the right LENGTH (the order is hidden and never read by the
    policy, which uses counts + the agent's tracked knowledge)."""
    shells = [ShellType.LIVE] * live + [ShellType.BLANK] * blank
    return GameState(
        config=config or GameConfig(),
        rng=random.Random(0),
        max_charges=max_charges,
        charges=list(charges),
        items=[list(items[0]), list(items[1])],
        shells=shells,
        live_remaining=live,
        blank_remaining=blank,
        current_player=current_player,
        saw_active=saw_active,
        cuffed=list(cuffed) if cuffed else [False, False],
        knowledge=knowledge or [Knowledge(), Knowledge()],
    )


def parse_frame(
    img: np.ndarray,
    calib: Calibration = DEFAULT_CALIBRATION,
    max_charges: int = 4,
    current_player: int = 0,
    knowledge: list[Knowledge] | None = None,
    config: GameConfig | None = None,
) -> GameState:
    """Parse a full frame into an observation GameState. `max_charges`, `current_player`,
    `saw/cuff` flags, and the agent's `knowledge` are tracked by the controller across
    frames (or read from extra UI cues); here we read charges/shells/items from pixels."""
    c0 = parse_charges(calib.charges_p0.crop(img))
    c1 = parse_charges(calib.charges_p1.crop(img))
    live, blank = parse_shells(calib.shells.crop(img))
    i0 = parse_item_grid(calib.items_p0.crop(img), calib.item_rows, calib.item_cols)
    i1 = parse_item_grid(calib.items_p1.crop(img), calib.item_rows, calib.item_cols)
    return build_perceived_state(
        [c0, c1], max_charges, live, blank, [i0, i1],
        current_player=current_player, knowledge=knowledge, config=config,
    )


# --------------------------------------------------------------------------- #
# Synthetic rendering (test fixture + executable spec of the regions)
# --------------------------------------------------------------------------- #
def _draw_pips(canvas, rect: Rect, n: int):
    H, W = canvas.shape[:2]
    region = rect.crop(canvas)
    rh, rw = region.shape[:2]
    r = max(3, min(rh, rw // 9) // 3)
    for i in range(n):
        cx = int((i + 0.5) * rw / max(n, 1))
        cv2.circle(region, (cx, rh // 2), r, (255, 255, 255), -1)


def _draw_shells(canvas, rect: Rect, live: int, blank: int):
    region = rect.crop(canvas)
    rh, rw = region.shape[:2]
    seq = [LIVE_BGR] * live + [BLANK_BGR] * blank
    n = len(seq)
    bw = int(rw / (n * 1.6)) if n else 0
    gap = int((rw - bw * n) / max(n + 1, 1))
    for i, col in enumerate(seq):
        x0 = gap + i * (bw + gap)
        cv2.rectangle(region, (x0, rh // 4), (x0 + bw, 3 * rh // 4), col, -1)


def _draw_item_grid(canvas, rect: Rect, counts, rows, cols):
    region = rect.crop(canvas)
    rh, rw = region.shape[:2]
    slots = []
    for it in range(NUM_ITEMS):
        slots += [it] * counts[it]
    slots = slots[: rows * cols]
    ch, cw = rh // rows, rw // cols
    pad = max(1, cw // 16)  # near-full fill so a cell's mean color ~= the item swatch
    for idx, it in enumerate(slots):
        r, c = divmod(idx, cols)
        cv2.rectangle(region, (c * cw + pad, r * ch + pad),
                      ((c + 1) * cw - pad, (r + 1) * ch - pad), ITEM_COLORS[it], -1)


def render_state_image(state: GameState, calib: Calibration = DEFAULT_CALIBRATION,
                       width: int = 800, height: int = 400) -> np.ndarray:
    """Draw a schematic frame encoding the state (for testing the parse pipeline)."""
    canvas = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    _draw_pips(canvas, calib.charges_p0, state.charges[0])
    _draw_pips(canvas, calib.charges_p1, state.charges[1])
    _draw_shells(canvas, calib.shells, state.live_remaining, state.blank_remaining)
    _draw_item_grid(canvas, calib.items_p0, state.items[0], calib.item_rows, calib.item_cols)
    _draw_item_grid(canvas, calib.items_p1, state.items[1], calib.item_rows, calib.item_cols)
    return canvas


def draw_debug_overlay(img: np.ndarray, state: GameState, agent_id: int = 0) -> np.ndarray:
    """Draw the parsed state back onto the frame — the debug HUD (spec §8). Use this to
    eyeball perception accuracy against the live game."""
    from .render import render_state
    out = img.copy()
    y = 16
    for line in render_state(state, agent_id).splitlines():
        cv2.putText(out, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        y += 16
    return out


# --------------------------------------------------------------------------- #
# Real-game classes (calibration-pending — need the live game to verify)
# --------------------------------------------------------------------------- #
class ScreenPerceiver:
    """Capture the game window with `mss` and parse it (Perceiver protocol).

    CALIBRATION REQUIRED: `Calibration` regions and the item classifier (`parse_item_grid`
    currently color-keys synthetic swatches) must be re-fit to the real UI before output
    is trustworthy. Replace `parse_item_grid` with `cv2.matchTemplate` over saved icon
    templates, and `parse_charges` with a digit classifier/OCR if the game shows numbers.
    """

    def __init__(self, monitor: dict | None = None, calib: Calibration = DEFAULT_CALIBRATION,
                 max_charges: int = 4):
        self.monitor = monitor  # mss bbox {"top","left","width","height"}; None = full screen
        self.calib = calib
        self.max_charges = max_charges
        self.knowledge = [Knowledge(), Knowledge()]  # tracked across frames by the controller
        self.current_player = 0
        self._sct = None

    def grab(self) -> np.ndarray:
        import mss
        if self._sct is None:
            self._sct = mss.mss()
        mon = self.monitor or self._sct.monitors[1]
        shot = self._sct.grab(mon)
        return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)

    def perceive(self) -> GameState:
        return parse_frame(self.grab(), self.calib, self.max_charges,
                           self.current_player, self.knowledge)


class MouseActuator:
    """Click actions into the game via `pynput` (Actuator protocol).

    CALIBRATION REQUIRED: `action_points` must map each action to real UI pixel targets.
    Clicks are paced (spec §9: avoid the patched fast-input exploit); the Controller
    re-perceives to confirm each action landed.
    """

    def __init__(self, action_points: dict[int, tuple[int, int]] | None = None,
                 click_delay: float = 0.15):
        self.action_points = action_points or {}
        self.click_delay = click_delay
        self._mouse = None

    def _click(self, x: int, y: int) -> None:
        import time
        from pynput.mouse import Button, Controller as Mouse
        if self._mouse is None:
            self._mouse = Mouse()
        self._mouse.position = (x, y)
        time.sleep(self.click_delay)
        self._mouse.click(Button.left, 1)
        time.sleep(self.click_delay)

    def act(self, action: int, state: GameState) -> None:
        if action not in self.action_points:
            raise NotImplementedError(
                f"no calibrated UI target for action {action}; calibrate action_points")
        x, y = self.action_points[action]
        self._click(x, y)
