# RegionGauss

Region-aware 3D Gaussian Splatting for scenes with moving distractors.

This repository extends [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
(currently based on the [Taming-3DGS](https://github.com/humansensinglab/taming-3dgs) codebase) with a
SAM-region similarity prior: every training view carries a per-pixel region label map, each region is
scored by the zero-mean normalised cross-correlation (ZNCC) between render and ground truth, and that
score becomes the supervision weight of the region. Regions the model cannot explain (a passer-by, a
hand in front of the lens, a hallucinated surface) lose most of their weight instead of being learned.

## What is added on top of 3DGS

| File | Contribution |
| --- | --- |
| `region_similarity.py` | `RegionPrior` (loads `regions/<image>.npz`, ZNCC per region), `weighted_photometric_loss` (L1 + DSSIM with per-pixel region weights `0.05 + 0.95 * relu(S)`), opacity guidance for distractor Gaussians |
| `scene/undistort.py` | Rectifies views whose COLMAP camera model is not pinhole (OpenCV coefficients) and warps the SAM label map with the same table, so labels stay pixel-aligned |
| `train.py` | `--sam_root`, `--report_every`, `--no_opacity_guidance`, `--sh_reset_start`, per-iteration HTML report and view dumps |

Everything else (rasteriser, densification, SH optimisation, exposure compensation, evaluation
protocol) is the upstream implementation.

## Installation

Python 3.10+ with a CUDA toolchain matching your PyTorch build.

```bash
pip install -r requirements.txt

# CUDA extensions (not vendored here)
pip install git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
pip install git+https://gitlab.inria.fr/bkerbl/simple-knn.git
pip install git+https://github.com/rahul-goel/fused-ssim.git
```

`fused_ssim` is imported unconditionally by `train.py`; the other two are the rasteriser and the
k-nearest-neighbour initialiser.

## Data layout

```
<scene>/
  images/                  # input views
  sparse/0/                # COLMAP cameras.bin / images.bin / points3D.bin
  mask/
    regions/<image>.npz    # SAM labels for the view <image>
```

Each `.npz` must contain an `(H, W)` integer array named `labels` (or a `(K, H, W)` boolean stack
named `regions`), where `-1` marks unlabelled pixels. Pass the directory that contains `regions/`:

```bash
python train.py -s <scene> --sam_root <scene>/mask -m output/<name> --eval
```

Without `--sam_root` the training falls back to the plain 3DGS loss.

## Training

```bash
python train.py -s data/spot --sam_root data/spot/mask -m output/spot --eval
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--sam_root <dir>` | enable the region prior (directory containing `regions/`) |
| `--no_opacity_guidance` | ablation: region weights only, no opacity guidance |
| `--report_every N` | write `report_<iter>.html` plus `views_train/` and `views_test/` every N iterations (`0` disables) |
| `--sh_reset_start N` | iteration from which the periodic high-order SH reset is applied |
| `--iterations`, `--resolution`, `--eval`, `--white_background` | standard 3DGS options |

## Rendering and metrics

```bash
python render.py -m output/<name>     # writes render/ and gt/ per split
python metrics.py -m output/<name>    # PSNR / SSIM / LPIPS from the rendered images
```

## Outputs

```
output/<name>/
  point_cloud/iteration_<iter>/point_cloud.ply
  views_train/, views_test/          # per-iteration renders (report_every)
  report_<iter>.html                 # side-by-side GT / render / region score
  render/, gt/                       # after render.py
  results.json                       # after metrics.py
```

## Licence and acknowledgements

`LICENSE.md` is the original 3D Gaussian Splatting research licence and still applies: research and
non-commercial use only. If you use this code, please cite the 3DGS paper (Kerbl et al., SIGGRAPH
2023) and the Taming-3DGS work it builds on.
