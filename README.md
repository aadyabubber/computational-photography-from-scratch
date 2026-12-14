# Computational Photography from Scratch

**Five classic computer-vision building blocks, implemented in Python with NumPy and OpenCV:** convolution written as matrix multiplication, a hand-built Canny edge detector plus a multi-scale variant, Fourier-domain filtering and hybrid images, Laplacian-pyramid blending, and an "accidental camera" that recovers the view outside a window from shadows on a wall.

<p align="center">
  <img src="assets/hybrid_zoom.gif" height="300" alt="Hybrid image: sad up close, happy from far away">
  &nbsp;
  <img src="assets/blending_cycle.gif" height="300" alt="Direct cut vs alpha feathering vs Laplacian pyramid blending">
</p>
<p align="center"><sub><b>Left:</b> a hybrid image. Up close you see a sad face; shrink it (or step back) and she smiles. <b>Right:</b> three ways to join two photos; the Laplacian pyramid blend hides the seam.</sub></p>

> Built for **EEE 515 Machine Vision & Pattern Recognition** (Arizona State University, Spring 2026).

---

## Contents

| # | Project | What it shows | Key techniques |
|---|---|---|---|
| 01 | [Image basics](01_image_basics) | How images are stored and resampled | BGR vs RGB, cropping, 10× down/upsampling, nearest vs bicubic interpolation error |
| 02 | [Convolution & edge detection](02_convolution_and_edges) | Convolution is just a (big, sparse) matrix multiply; Canny built step by step | Convolution matrix **H**, Gaussian blur, Sobel gradients, non-max suppression, hysteresis, **AMCanny** (my multi-scale + adaptive-threshold variant) |
| 03 | [Fourier analysis & hybrid images](03_fourier_and_hybrid_images) | What frequencies and phase mean in an image | 2D FFT, low/high/band-pass masks, magnitude–phase swap, Oliva–Torralba hybrid images |
| 04 | [Pyramid blending](04_pyramid_blending) | Seamless image compositing | Gaussian & Laplacian pyramids, perfect reconstruction, Burt–Adelson multiresolution blending |
| 05 | [Pinspeck camera](05_pinspeck_camera) | Turning a room into a camera | Video background estimation, frame differencing, Torralba–Freeman "accidental cameras" |

---

## Quick start

```bash
git clone https://github.com/aadyabubber/computational-photography-from-scratch.git
cd computational-photography-from-scratch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python 01_image_basics/image_basics.py
python 02_convolution_and_edges/convolution_and_canny.py
python 03_fourier_and_hybrid_images/fourier_and_hybrid.py
python 04_pyramid_blending/pyramid.py
python 04_pyramid_blending/blending.py
python 05_pinspeck_camera/pinspeck_camera.py      # needs livingroom.mov, see below
```

Every script reads its inputs from its own folder and writes results to that folder's `outputs/`. The repo already includes the outputs, so you can browse results without running anything.

---

## 01 · Image basics

Loads two photos with OpenCV and explores how pixels are stored and resampled.

- **BGR vs RGB:** OpenCV loads channels as Blue-Green-Red. If you plot them as-is, reds and blues swap.
- **Down/upsampling:** shrink 10× with area averaging, then blow back up with *nearest-neighbour* and *bicubic* interpolation, and measure what was lost.

| BGR vs RGB | Nearest vs bicubic upsampling |
|---|---|
| ![](01_image_basics/outputs/output_1a_bgr_vs_rgb.png) | ![](01_image_basics/outputs/output_1d_upsample.png) |

**Result:** bicubic interpolation loses ~16% less information than nearest-neighbour (sum of absolute error 1.60 M vs 1.91 M). Neither can bring back detail that downsampling threw away.

---

## 02 · Convolution as matrix multiplication + Canny edge detection

**Idea:** a 2D convolution is a linear operation, so it can be written as `y = H · vec(I)`. Here `vec(I)` is the image flattened into one long vector, and **H** is a sparse matrix where each row holds the kernel weights in the right places.

`convolution_and_canny.py`:
1. **Builds H** for "full" zero-padded convolution and checks it by hand on a 3×3 image with a 3×3 edge kernel (5×5 output).
2. Generalises to `full` / `same` / `valid` padding. For large images it switches to `cv2.filter2D`, because a dense H for a 400×300 image would hold 120k × 120k entries.
3. **Canny from scratch:** Gaussian blur → Sobel gradients → magnitude & direction → non-maximum suppression → double threshold → hysteresis.
4. **AMCanny (my variant):** computes gradients at two blur scales (σ = 1, 2), keeps the strongest response per pixel, and picks thresholds from the image's own statistics (mean + std of the edge map) instead of fixed numbers.

![Canny comparison](02_convolution_and_edges/outputs/comparison_figure.png)

| | From-scratch Canny | OpenCV Canny | AMCanny |
|---|---|---|---|
| Edge pixel density | 13.8% | 24.2% | 8.1% |
| Runtime (400×300) | ~0.09 s | ~0.001 s | ~0.08 s* |

OpenCV is ~100× faster because it is optimised C++. With OpenCV's fixed thresholds (50/120), the busy market texture becomes a mess of noise edges. The from-scratch version keeps cleaner, connected contours. AMCanny's data-driven thresholds go further and keep only the strongest, most structural edges (object outlines, the scarf, the table edge).

<sub>*AMCanny runs two blur scales, so it does roughly twice the filtering work of the baseline.</sub>

---

## 03 · Fourier analysis & hybrid images

`fourier_and_hybrid.py`:
- **2D FFT:** shows the log-magnitude and phase spectra of a face image.
- **Frequency filtering:** circular low-pass (blur), high-pass (edges only) and a diagonal band-pass mask, applied by multiplying in the frequency domain.
- **Magnitude/phase swap:** combines the magnitude of image A with the phase of image B. The result looks like **B**, which shows that *phase carries the structure*.
- **Hybrid image** ([Oliva, Torralba & Schyns, SIGGRAPH 2006](https://dl.acm.org/doi/10.1145/1141911.1141919)): the low frequencies of a happy face plus the high frequencies of a sad face. Your visual system reads high frequencies up close and low frequencies from far away.

| Phase carries structure | Hybrid image |
|---|---|
| ![](03_fourier_and_hybrid_images/outputs/P3c.png) | ![](03_fourier_and_hybrid_images/outputs/p3d.png) |

`fourier_stats.py` prints the spectrum statistics before and after each filter.

---

## 04 · Laplacian pyramid blending

- **`pyramid.py`** builds a 6-level Gaussian pyramid (repeated blur + downsample) and a Laplacian pyramid (the detail lost at each level). It then collapses the Laplacian pyramid back and confirms **perfect reconstruction** (max error ≈ 1e-7, i.e. floating-point noise).
- **`blending.py`** blends three photo pairs (cat|dog, desert|sea, forest|alpine) three ways:
  1. **Direct:** a hard left/right cut leaves an obvious seam.
  2. **Alpha:** a Gaussian-feathered mask softens the seam but ghosts fine detail.
  3. **Multiresolution** ([Burt & Adelson, 1983](https://persci.mit.edu/pub_pdfs/spline83.pdf)): blends each Laplacian level with a mask blurred to the same scale. Coarse structure mixes over a wide region and fine detail over a narrow one, so the seam disappears.

| Gaussian pyramid | Laplacian pyramid |
|---|---|
| ![](04_pyramid_blending/outputs/desert_gaussian_pyr.png) | ![](04_pyramid_blending/outputs/desert_laplacian_pyr.png) |

---

## 05 · Pinspeck camera: seeing outside through a wall

<p align="center"><img src="assets/pinspeck_demo.gif" width="720" alt="Original video vs difference video"></p>

When a person stands in front of a window, they block part of the light coming in. The **difference** between an empty-room reference frame and the current frame is the light that the person blocked. That is the same as an image taken through a pinhole shaped like the person, so the wall becomes an "inverse pinhole" (**pinspeck**) camera that projects the outdoor scene ([Torralba & Freeman, *Accidental pinhole and pinspeck cameras*, CVPR 2012](https://people.csail.mit.edu/torralba/research/accidentalcameras/)).

`pinspeck_camera.py`:
1. Streams the video frame by frame (it never loads the whole video into RAM).
2. Estimates a clean **reference frame** with a memory-safe approximate median over sampled frames.
3. Writes a **difference video** (`reference − frame`) that shows the hidden signal.
4. Finds a bright patch, crops it, boosts contrast with **CLAHE**, and places it next to a photo of the real outdoor view.

`select_pinspeck_roi.py` lets you pick the patch by hand. The automatic picker is a simple brightness heuristic and can lock onto the person instead of the wall, so manual selection gives a cleaner crop.

**Data:** `livingroom.mov` (≈160 MB, from the Torralba & Freeman accidental-cameras dataset) is too large for GitHub. Place it in `05_pinspeck_camera/` to re-run. Precomputed frames and results are in `05_pinspeck_camera/outputs/`.

---

## What I learned

- Convolution, filtering and pyramids are all **linear operators**. Seeing them as matrices explains padding, separability and why FFT-based filtering is fast.
- **Phase matters more than magnitude** for recognising structure in an image.
- **Multi-scale thinking** (pyramids, multi-scale Canny) is the common thread behind blending, edge detection and, later, CNN feature hierarchies.
- Classical, well-understood baselines (OpenCV Canny) are hard to beat on speed. Building them from scratch is how you learn which knob controls what.

## Tech stack

Python · NumPy · OpenCV · Matplotlib

## Author

**Aadya Bubber**, MS Robotics & Autonomous Systems (AI), Arizona State University
