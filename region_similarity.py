"""Region-level similarity weighting for 3D Gaussian Splatting.

Each training view carries SAM region labels (one integer id per pixel).  For every
region we compute the zero-mean normalised cross-correlation between the current
render and the ground truth, over the pixels of that region only,

    S_i = ZNCC(render, GT)      inside region i      (no local window)

and use it as that region's loss weight

    w(p) = 0.05 + 0.95 * relu(S_{region(p)})     (0 outside every region)

so a region that the render does not explain (a distractor, a hallucinated surface)
loses most of its supervisory weight, while a well explained region keeps it.

The same file provides the weighted photometric loss (L1 + DSSIM with the 11x11 SSIM
map) used by the training loop.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.loss_utils import create_window


class RegionPrior:
    def __init__(self, root, device="cuda"):
        self.root = Path(root)
        self.device = torch.device(device)
        self.cache = {}
        self.weights = {}
        self.labels_cache = {}

    @staticmethod
    def name_of(cam):
        return Path(cam.image_name).stem

    def labels(self, cam):
        key = (cam.image_name, cam.image_height, cam.image_width)
        if key not in self.labels_cache:
            with np.load(self.root / "regions" / f"{self.name_of(cam)}.npz") as f:
                arr = f["labels"] if "labels" in f.files else f["regions"]
            try:
                from scene import undistort as _und
                arr = _und.warp_labels(arr, str(self.root.parent))
            except Exception:
                pass
            if arr.ndim == 2:
                lab = arr.astype(np.int32)
                lab[lab < 0] = -1
            else:
                masks = arr.astype(bool)
                lab = np.full(masks.shape[1:], -1, np.int32)
                for k in sorted(range(len(masks)), key=lambda i: int(masks[i].sum()),
                                reverse=True):
                    lab[masks[k]] = k
            lab = cv2.resize(lab, (cam.image_width, cam.image_height),
                             interpolation=cv2.INTER_NEAREST)
            self.labels_cache[key] = torch.from_numpy(lab).long().to(self.device)
        return self.labels_cache[key]

    @torch.no_grad()
    def region_scores(self, render, gt, labels, n):
        """ZNCC(render, GT) per region, computed over the mask pixels only.

        No local window: the statistics are accumulated over the whole region,

            mu_x = E_mask[x],  mu_y = E_mask[y]
            r = (E_mask[x*y] - mu_x*mu_y) / (sqrt(E[x^2]-mu_x^2) * sqrt(E[y^2]-mu_y^2) + eps)

        and the channels are combined by the arithmetic mean of the per-channel r.
        ZNCC is invariant to an affine intensity change, so a global exposure or
        white-balance shift cannot move the weights.  Degenerate regions (undefined in
        the textbook definition): both flat -> mean agreement 1-|mu_x-mu_y|, only one
        flat -> 0.
        """
        m = (labels >= 0).to(render.dtype)
        idx = labels.clamp(0, max(int(n) - 1, 0)).reshape(-1)
        h, w_ = render.shape[-2:]
        cnt = torch.bincount(labels.reshape(-1)[m.reshape(-1) > 0],
                             minlength=int(n))[:int(n)].clamp_min(1).to(render.dtype)

        def moments(x):
            v = (x * m).reshape(3, h * w_).T
            s1 = x.new_zeros((int(n), 3))
            s2 = x.new_zeros((int(n), 3))
            s1.index_add_(0, idx, v)
            s2.index_add_(0, idx, v * v)
            return s1 / cnt[:, None], s2 / cnt[:, None]

        def zncc(x, y):
            mx, ex2 = moments(x)
            my, ey2 = moments(y)
            vxy = x.new_zeros((int(n), 3))
            vxy.index_add_(0, idx, (x * m).reshape(3, h * w_).T * (y * m).reshape(3, h * w_).T)
            vxy = vxy / cnt[:, None]
            sx = (ex2 - mx * mx).clamp_min(0.0).sqrt()
            sy = (ey2 - my * my).clamp_min(0.0).sqrt()
            corr = (vxy - mx * my) / (sx * sy + 1e-8)
            flat_x = sx.amax(1) < 1e-6
            flat_y = sy.amax(1) < 1e-6
            agree = (1.0 - (mx - my).abs().mean(1)).clamp(0.0, 1.0)
            sc = torch.relu(corr).mean(1)
            sc = torch.where(flat_x & flat_y, agree, sc)
            sc = torch.where(flat_x ^ flat_y, torch.zeros_like(sc), sc)
            return torch.nan_to_num(sc, nan=0.0, posinf=1.0, neginf=0.0)

        return zncc(render, gt), cnt

    @torch.no_grad()
    def weight_map(self, cam, render, gt, floor=0.05, scale=0.95):
        """Per-pixel loss weight of this view plus its region labels."""
        labels = self.labels(cam)
        n = int(labels[labels >= 0].max()) + 1 if bool((labels >= 0).any()) else 0
        if n == 0:
            return torch.zeros_like(labels, dtype=torch.float32), labels
        score, _ = self.region_scores(render.detach().clamp(0, 1), gt.detach().clamp(0, 1),
                                      labels, n)
        score = score.clamp(0.0, 1.0)
        idx = labels.clamp(0, max(n - 1, 0))
        weight = floor + scale * score[idx]
        weight = torch.where(labels >= 0, weight, torch.zeros_like(weight))
        self.weights[self.name_of(cam)] = score.detach().cpu()
        return torch.nan_to_num(weight, nan=0.0, posinf=1.0, neginf=0.0), labels


def weighted_photometric_loss(image, gt, weight, accepted, l1_weight=0.8, ssim_weight=0.2):
    """mean(w * [(1-lambda)*|image-gt| + lambda*(1-SSIM_map)]) over the image."""
    m = accepted.to(image).reshape(1, 1, *image.shape[-2:])
    w = weight.to(image).reshape_as(m) * m
    if not bool(m.any()):
        return image.sum() * 0
    window = create_window(11, image.shape[0]).to(image)
    mu1 = F.conv2d(image[None], window, padding=5, groups=3)
    mu2 = F.conv2d(gt[None], window, padding=5, groups=3)
    # clamp the variances: float32 cancellation makes them slightly negative in flat
    # regions, which would flip the SSIM denominator and let the map explode
    sigma1 = (F.conv2d((image * image)[None], window, padding=5, groups=3) - mu1 * mu1).clamp_min(0.0)
    sigma2 = (F.conv2d((gt * gt)[None], window, padding=5, groups=3) - mu2 * mu2).clamp_min(0.0)
    sigma12 = F.conv2d((image * gt)[None], window, padding=5, groups=3) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (sigma1 + sigma2 + c2)).clamp_min(1e-8)
    ssim_map = ssim_map.clamp(-1.0, 1.0)
    dssim = 1.0 - ssim_map.mean(1, keepdim=True)
    per_pixel = l1_weight * (image - gt).abs() + ssim_weight * dssim
    return (per_pixel * w).mean()
