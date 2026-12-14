"""
Standalone script for ONLY Problem 6(d):
Interactive ROI selection + crop + compare with outdoor image.

REQUIREMENTS in P5/outputs/ :
  - lr_frame_occ.png
  - lr_diff.png

REQUIREMENT in P5/ :
  - Outdoorimage-1.png

Outputs created in P5/outputs/ :
  - lr_frame_with_box.png
  - pinspeck_crop.png
  - pinspeck_vs_outdoor.png
"""

import os
import cv2
import numpy as np

# Make sure we run from the P5 folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

def run_6d_interactive():
    # Load the two images you already created in 6(c)
    frame = cv2.imread(os.path.join(OUTDIR, "lr_frame_occ.png"))
    diff = cv2.imread(os.path.join(OUTDIR, "lr_diff.png"))

    if frame is None or diff is None:
        raise FileNotFoundError(
            "Missing lr_frame_occ.png or lr_diff.png in outputs/. "
            "Run p5.py first!"
        )

    print("Select the bright rectangular patch on the wall (pinspeck region).")
    print("Press ENTER or SPACE to confirm.")

    # ---- INTERACTIVE ROI SELECTION ----
    roi = cv2.selectROI(
        "Select pinspeck region (on DIFFERENCE image)",
        diff,
        fromCenter=False,
        showCrosshair=True
    )
    cv2.destroyAllWindows()

    x, y, w, h = map(int, roi)

    if w <= 0 or h <= 0:
        print("ROI cancelled or invalid.")
        return

    # ---- Save frame with box drawn ----
    vis = frame.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.imwrite(os.path.join(OUTDIR, "lr_frame_with_box.png"), vis)

    # ---- Crop from difference image ----
    crop = diff[y:y + h, x:x + w].copy()

    # ---- Enhance crop with CLAHE ----
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    crop2 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    cv2.imwrite(os.path.join(OUTDIR, "pinspeck_crop.png"), crop2)

    # ---- Side-by-side comparison with outdoor image ----
    outdoor = cv2.imread("Outdoorimage-1.png")

    if outdoor is not None:
        hc, wc = crop2.shape[:2]
        outdoor_rs = cv2.resize(outdoor, (wc, hc))
        comparison = np.hstack([crop2, outdoor_rs])
        cv2.imwrite(os.path.join(OUTDIR, "pinspeck_vs_outdoor.png"), comparison)
        print("Saved: pinspeck_vs_outdoor.png")
    else:
        print("Outdoorimage-1.png not found; skipping comparison.")

    print("Saved:")
    print("- lr_frame_with_box.png")
    print("- pinspeck_crop.png")

if __name__ == "__main__":
    run_6d_interactive()
