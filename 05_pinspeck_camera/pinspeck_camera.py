"""
Problem 6: Pinspeck Cameras (Torralba & Freeman) — FINAL COMPLETE CODE

This script performs parts (b)–(d) end-to-end, with low memory usage:
(b) Loads livingroom.mov and saves sample frames
(c) Computes a reference frame WITHOUT stacking all frames into RAM
    (supports: best_frame, average, median_approx)
    Writes a difference video similar to livingroomoutput.avi
(d) Lets you interactively select a pinspeck ROI on the difference image,
    then saves:
      - lr_frame_with_box.png
      - pinspeck_crop.png (CLAHE enhanced)
      - pinspeck_vs_outdoor.png (side-by-side with Outdoorimage-1.png if present)

Put these files in the SAME folder as this script:
  - livingroom.mov
  - Outdoorimage-1.png   (your outdoor ground truth image; optional but recommended)

Outputs go to ./outputs/

Run:
  python p5.py
"""

import os
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)


# -----------------------------
# Video helpers
# -----------------------------
def get_video_info(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, (w, h), n


def save_three_sample_frames(video_path: str):
    """
    Robustly saves first, middle, and a valid last frame using seeking,
    so it won't crash when the last index is not readable.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        raise RuntimeError("Video frame count unavailable.")

    def grab_frame_at(idx: int):
        idx = max(0, min(idx, n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        return ok, frame, idx

    # first
    ok0, f0, _ = grab_frame_at(0)
    if not ok0:
        cap.release()
        raise RuntimeError("Could not read first frame.")

    # middle
    mid_idx = n // 2
    okm, fm, used_mid = grab_frame_at(mid_idx)
    if not okm:
        okm, fm, used_mid = grab_frame_at(max(mid_idx - 5, 0))
        if not okm:
            cap.release()
            raise RuntimeError("Could not read middle frame.")

    # last (backtrack if needed)
    last_idx = n - 1
    okL, fL, used_last = grab_frame_at(last_idx)
    back = 1
    while not okL and (last_idx - back) >= 0 and back < 50:
        okL, fL, used_last = grab_frame_at(last_idx - back)
        back += 1
    if not okL:
        cap.release()
        raise RuntimeError("Could not read a valid last frame (even after backtracking).")

    cap.release()

    cv2.imwrite(os.path.join(OUTDIR, "lr_frame_000.png"), f0)
    cv2.imwrite(os.path.join(OUTDIR, "lr_frame_mid.png"), fm)
    cv2.imwrite(os.path.join(OUTDIR, "lr_frame_last.png"), fL)

    print(f"Saved sample frames: first=0, mid={used_mid}, last~={used_last} (n={n})")


# -----------------------------
# Reference computation (low memory)
# -----------------------------
def compute_reference_stream(
    video_path: str,
    strategy: str = "median_approx",
    sample_k: int = 120,
    stride: int = 1,
):
    """
    Compute a reference frame WITHOUT storing all frames.

    strategy:
      - best_frame   : choose single frame with highest mean brightness
      - average      : running mean over frames (float32 HxWx3 only)
      - median_approx: sample K frames uniformly, take median over only those K frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if strategy == "best_frame":
        best = None
        best_score = -1.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                score = float(gray.mean())
                if score > best_score:
                    best_score = score
                    best = frame.copy()
            idx += 1
        cap.release()
        if best is None:
            raise RuntimeError("Could not compute best_frame reference.")
        return best, fps, total

    if strategy == "average":
        mu = None
        count = 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                x = frame.astype(np.float32)
                if mu is None:
                    mu = x
                    count = 1
                else:
                    count += 1
                    mu += (x - mu) / count
            idx += 1
        cap.release()
        if mu is None:
            raise RuntimeError("Could not compute average reference.")
        return np.clip(mu, 0, 255).astype(np.uint8), fps, total

    if strategy == "median_approx":
        if sample_k <= 0:
            cap.release()
            raise ValueError("sample_k must be > 0 for median_approx")

        # sample indices across full video
        sample_idxs = np.linspace(0, max(total - 1, 0), sample_k).astype(int)
        idx_set = set(sample_idxs.tolist())

        samples = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in idx_set:
                samples.append(frame)
            idx += 1

        cap.release()

        if len(samples) == 0:
            raise RuntimeError("No samples collected for median_approx. Check sample_k/video.")

        stack = np.stack(samples, axis=0).astype(np.uint8)         # (K,H,W,3)
        ref = np.median(stack.astype(np.uint16), axis=0).astype(np.uint8)
        return ref, fps, total

    cap.release()
    raise ValueError(f"Unknown strategy: {strategy}")


# -----------------------------
# Difference computation
# -----------------------------
def difference_frame(ref_bgr_u8: np.ndarray, frame_bgr_u8: np.ndarray, mode: str = "ref_minus_frame") -> np.ndarray:
    """
    Returns uint8 BGR difference with contrast stretching.
    mode:
      - ref_minus_frame: highlights where frame got darker (occluder blocks light)
      - absdiff: absolute difference
    """
    ref = ref_bgr_u8.astype(np.int16)
    frm = frame_bgr_u8.astype(np.int16)

    if mode == "ref_minus_frame":
        diff = ref - frm
        diff = np.clip(diff, 0, 255).astype(np.uint8)
    elif mode == "absdiff":
        diff = cv2.absdiff(ref_bgr_u8, frame_bgr_u8)
    else:
        raise ValueError("Unknown diff mode")

    # contrast stretch for visibility
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    p1, p99 = np.percentile(gray, [1, 99])
    if p99 <= p1 + 1e-6:
        return diff
    diff_f = (diff.astype(np.float32) - p1) * (255.0 / (p99 - p1))
    return np.clip(diff_f, 0, 255).astype(np.uint8)


def write_difference_video_stream(
    video_path: str,
    ref_bgr_u8: np.ndarray,
    out_path: str,
    diff_mode: str = "ref_minus_frame",
    save_demo: bool = True,
):
    """
    Second pass through the video to write difference frames to an AVI.
    Also saves lr_ref.png, lr_frame_occ.png, lr_diff.png for the report.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(out_path, fourcc, fps if fps > 0 else 20.0, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter: {out_path}")

    demo_target = n // 2
    demo_frame = None
    demo_diff = None

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        d = difference_frame(ref_bgr_u8, frame, mode=diff_mode)
        writer.write(d)

        if save_demo and idx == demo_target:
            demo_frame = frame.copy()
            demo_diff = d.copy()

        idx += 1

    cap.release()
    writer.release()

    if save_demo and demo_frame is not None:
        cv2.imwrite(os.path.join(OUTDIR, "lr_ref.png"), ref_bgr_u8)
        cv2.imwrite(os.path.join(OUTDIR, "lr_frame_occ.png"), demo_frame)
        cv2.imwrite(os.path.join(OUTDIR, "lr_diff.png"), demo_diff)


# -----------------------------
# ROI selection + pinspeck crop + comparison (Part d)
# -----------------------------
def select_roi_and_save_auto(outdoor_filename: str = "Outdoorimage-1.png"):
    """
    AUTO 6(d): automatically finds a pinspeck-like bright patch in lr_diff.png
    and saves:
      - lr_frame_with_box.png
      - pinspeck_crop.png
      - pinspeck_vs_outdoor.png (if outdoor image exists)
    """
    demo_frame = cv2.imread(os.path.join(OUTDIR, "lr_frame_occ.png"), cv2.IMREAD_COLOR)
    demo_diff  = cv2.imread(os.path.join(OUTDIR, "lr_diff.png"), cv2.IMREAD_COLOR)

    if demo_frame is None or demo_diff is None:
        print("AUTO ROI skipped: missing lr_frame_occ.png or lr_diff.png in outputs/")
        return

    gray = cv2.cvtColor(demo_diff, cv2.COLOR_BGR2GRAY)

    # Smooth to reduce noise
    gray_blur = cv2.GaussianBlur(gray, (9, 9), 0)

    # Threshold: keep only top bright pixels (adaptive to lighting)
    thr = np.percentile(gray_blur, 99.2)  # tweak 99.0–99.6 if needed
    bw = (gray_blur >= thr).astype(np.uint8) * 255

    # Clean up blobs
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8), iterations=1)

    # Find connected components and pick the best candidate
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num <= 1:
        print("AUTO ROI failed: no bright region found. Try lowering percentile (e.g., 99.0).")
        return

    # stats: [x,y,w,h,area] for each component; skip background at index 0
    best_i = None
    best_score = -1.0
    H, W = gray.shape[:2]

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 200:          # ignore tiny noise
            continue
        if area > 0.20 * H * W: # ignore huge regions (window glow etc.)
            continue

        # Score prefers compact-ish bright regions (pinspeck patch)
        score = area / (w * h + 1e-6)
        if score > best_score:
            best_score = score
            best_i = i

    if best_i is None:
        print("AUTO ROI failed: only noise/huge blobs. Try tweaking area thresholds.")
        return

    x, y, w, h, area = stats[best_i]

    # Add padding so we include the whole patch
    pad = 30
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)

    # Save frame with ROI box
    vis = demo_frame.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 3)
    cv2.imwrite(os.path.join(OUTDIR, "lr_frame_with_box.png"), vis)

    # Crop from difference image
    crop = demo_diff[y0:y1, x0:x1].copy()

    # Enhance crop: CLAHE on L channel
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    crop2 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    cv2.imwrite(os.path.join(OUTDIR, "pinspeck_crop.png"), crop2)

    # Side-by-side with outdoor image (if available)
    outdoor = cv2.imread(outdoor_filename, cv2.IMREAD_COLOR)
    if outdoor is not None:
        hc, wc = crop2.shape[:2]
        outdoor_rs = cv2.resize(outdoor, (wc, hc), interpolation=cv2.INTER_AREA)
        comparison = np.hstack([crop2, outdoor_rs])
        cv2.imwrite(os.path.join(OUTDIR, "pinspeck_vs_outdoor.png"), comparison)
        print("Saved pinspeck_vs_outdoor.png")
    else:
        print(f"{outdoor_filename} not found; skipping comparison.")

    print("AUTO 6(d) saved: lr_frame_with_box.png, pinspeck_crop.png")



# -----------------------------
# Main
# -----------------------------
def main():
    video_path = "livingroom.mov"  # place next to this script

    fps, (w, h), n = get_video_info(video_path)
    print(f"Video info: {n} frames, {w}x{h}, fps={fps:.2f}")

    # (b) Save sample frames
    save_three_sample_frames(video_path)

    # (c) Reference strategy:
    #   - "median_approx" is robust and memory-safe
    #   - "best_frame" is simplest and fast
    #   - "average" is also memory-safe
    ref_strategy = "median_approx"  # change if you want: "best_frame", "average"
    diff_mode = "ref_minus_frame"   # change if you want: "absdiff"

    ref, _, _ = compute_reference_stream(video_path, strategy=ref_strategy, sample_k=120, stride=1)
    cv2.imwrite(os.path.join(OUTDIR, "lr_ref.png"), ref)
    print(f"Computed reference using strategy='{ref_strategy}'")

    # (c) Write difference video + demo images
    out_video = os.path.join(OUTDIR, "livingroom_output.avi")
    write_difference_video_stream(video_path, ref, out_video, diff_mode=diff_mode, save_demo=True)
    print(f"Wrote difference video: {out_video}")

    # (d) Interactive ROI selection + save crop + compare with Outdoorimage-1.png
    select_roi_and_save_auto(outdoor_filename="Outdoorimage-1.png")

    print("DONE - Check outputs/ folder.")


if __name__ == "__main__":
    main()
