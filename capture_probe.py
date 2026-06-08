"""Read-only probe: can we capture the screen from this execution context?
Saves a frame to captures/ and reports basic stats. Does NOT click anything."""
import os
import sys

os.makedirs("captures", exist_ok=True)
try:
    import mss
    import numpy as np
    import cv2
except Exception as e:
    print("IMPORT-FAIL:", e)
    sys.exit(1)

try:
    with mss.mss() as sct:
        print("monitors:", sct.monitors)
        mon = sct.monitors[1]  # primary
        shot = sct.grab(mon)
        img = np.array(shot)  # BGRA
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        path = os.path.abspath("captures/screen_full.png")
        cv2.imwrite(path, bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print("shape:", bgr.shape)
        print("brightness mean/min/max:", float(gray.mean()), int(gray.min()), int(gray.max()))
        print("nonblack_fraction:", float((gray > 10).mean()))
        # also save a downscaled version for quick viewing
        small = cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2))
        cv2.imwrite(os.path.abspath("captures/screen_half.png"), small)
        print("SAVED:", path)
except Exception as e:
    print("CAPTURE-FAIL:", type(e).__name__, e)
    sys.exit(2)
