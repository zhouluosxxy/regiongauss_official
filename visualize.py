"""Figures and the per-evaluation HTML report.

Every report shows the held-out metrics plus one five-panel figure per view of the
scene: GT | render | |GT - render| | SAM regions | region label (0/1).
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from utils.loss_utils import ssim as ssim_scalar


def _to_u8(x):
    arr = x.clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0)[:, :, ::-1]
    return (arr * 255).astype(np.uint8)


def _panel(img, title):
    bar = np.full((22, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1,
                cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def _header(width, text):
    bar = np.full((26, width, 3), 45, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 250, 250), 1,
                cv2.LINE_AA)
    return bar


def _palette(n):
    rng = np.random.RandomState(0)
    return rng.randint(40, 255, size=(max(int(n), 1), 3)).astype(np.uint8)


def psnr(pred, gt):
    mse = ((pred.clamp(0, 1) - gt.clamp(0, 1)) ** 2).mean()
    return float(-10.0 * torch.log10(mse.clamp_min(1e-12)))


_lpips_model = None


def lpips(pred, gt):
    global _lpips_model
    try:
        import lpips as lpips_lib
        if _lpips_model is None:
            _lpips_model = lpips_lib.LPIPS(net="alex").cuda().eval()
        with torch.no_grad():
            return float(_lpips_model((pred.clamp(0, 1)[None] * 2 - 1),
                                      (gt.clamp(0, 1)[None] * 2 - 1)))
    except Exception:
        return None


@torch.no_grad()
def view_panels(cam, gaussians, prior, render_fn, background, pipe):
    """Five-panel figure of one view, titled with the image name."""
    pkg = render_fn(cam, gaussians, pipe, background)
    image = pkg["render"]
    gt = cam.original_image[:3].float().cuda()
    weight, labels = prior.weight_map(cam, image, gt)

    residual = (gt - image).abs().mean(0, keepdim=True)
    residual = cv2.applyColorMap((residual[0].clamp(0, 1) * 255).byte().cpu().numpy(),
                                 cv2.COLORMAP_JET)

    lut = _palette(int(labels.max()) + 1 if bool((labels >= 0).any()) else 1)
    lab_np = labels.cpu().numpy()
    valid = lab_np >= 0
    regions = np.zeros((*lab_np.shape, 3), np.uint8)
    regions[valid] = lut[lab_np[valid] % len(lut)]

    # label 1 <=> the region weight is below the neutral midpoint of the affine map
    judge = np.zeros((*lab_np.shape, 3), np.uint8)
    low = (weight < 0.5).cpu().numpy()
    judge[valid & ~low] = (60, 200, 60)
    judge[valid & low] = (60, 60, 220)
    judge[~valid] = (35, 35, 35)

    panels = [_panel(_to_u8(gt), "GT"),
              _panel(_to_u8(image), "render"),
              _panel(residual, "|GT - render|"),
              _panel(regions, "SAM regions"),
              _panel(judge, "region label: 0 (green) / 1 (red)")]
    sep = np.full((panels[0].shape[0], 4, 3), 255, np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.concatenate([row, sep, p], axis=1)
    return np.concatenate([_header(row.shape[1], cam.image_name), row], axis=0), image, gt


@torch.no_grad()
def save_views(folder, cameras, gaussians, prior, render_fn, background, pipe, step):
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for cam in cameras:
        panels, _, _ = view_panels(cam, gaussians, prior, render_fn, background, pipe)
        name = f"{step:06d}_{Path(cam.image_name).stem}.jpg"
        cv2.imwrite(str(folder / name), panels, [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append((folder.name + "/" + name, cam.image_name))
    return written


@torch.no_grad()
def evaluate(cameras, gaussians, render_fn, background, pipe, step, out):
    rows = []
    for cam in cameras:
        image = render_fn(cam, gaussians, pipe, background)["render"]
        gt = cam.original_image[:3].float().cuda()
        rows.append({"view": cam.image_name, "PSNR": psnr(image, gt),
                     "SSIM": float(ssim_scalar(image.clamp(0, 1)[None], gt.clamp(0, 1)[None])),
                     "LPIPS": lpips(image, gt)})
    mean = {"PSNR": float(np.mean([r["PSNR"] for r in rows])),
            "SSIM": float(np.mean([r["SSIM"] for r in rows]))}
    if rows and all(r["LPIPS"] is not None for r in rows):
        mean["LPIPS"] = float(np.mean([r["LPIPS"] for r in rows]))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"metrics_{step:06d}.json").write_text(
        json.dumps({"iteration": step, "mean": mean, "per_view": rows}, indent=2))
    text = "[EVAL] iter=%d PSNR=%.3f SSIM=%.4f" % (step, mean["PSNR"], mean["SSIM"])
    if "LPIPS" in mean:
        text += " LPIPS=%.4f" % mean["LPIPS"]
    print(text, flush=True)
    return mean, rows


def write_report(path, scene_name, step, mean, rows, test_views, train_views):
    def fmt(v, nd=4):
        return "-" if v is None else f"{v:.{nd}f}"

    per_view = {r["view"]: r for r in rows}
    metrics_rows = "".join(
        f"<tr><td>{r['view']}</td><td>{r['PSNR']:.3f}</td><td>{r['SSIM']:.4f}</td>"
        f"<td>{fmt(r['LPIPS'])}</td></tr>" for r in rows)

    def gallery(title, items):
        if not items:
            return ""
        cells = []
        for src, name in items:
            r = per_view.get(name)
            cap = name if r is None else (
                f"{name} &mdash; PSNR {r['PSNR']:.3f} &middot; SSIM {r['SSIM']:.4f}"
                f" &middot; LPIPS {fmt(r['LPIPS'])}")
            cells.append(f'<figure><a href="{src}"><img src="{src}" loading="lazy" alt="{name}">'
                         f'</a><figcaption>{cap}</figcaption></figure>')
        return f"<h2>{title} ({len(items)})</h2>" + "".join(cells)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{scene_name} @ {step}</title>
<style>
body{{background:#141414;color:#ddd;font:14px system-ui,sans-serif;margin:24px}}
h1{{font-size:20px;font-weight:600}} h2{{font-size:16px;margin-top:28px}}
table{{border-collapse:collapse;margin-top:8px}}
th,td{{border:1px solid #333;padding:4px 10px;text-align:right}}
th{{background:#1e1e1e}} td:first-child,th:first-child{{text-align:left}}
figure{{margin:22px 0}} img{{width:100%;max-width:1800px;border:1px solid #333;display:block}}
figcaption{{color:#c9c9c9;font-size:13px;margin-top:6px}}
</style></head><body>
<h1>{scene_name} &mdash; iteration {step}</h1>
<h2>Held-out metrics</h2>
<table><tr><th>PSNR</th><th>SSIM</th><th>LPIPS</th></tr>
<tr><td>{mean['PSNR']:.3f}</td><td>{mean['SSIM']:.4f}</td><td>{fmt(mean.get('LPIPS'))}</td></tr></table>
<table><tr><th>view</th><th>PSNR</th><th>SSIM</th><th>LPIPS</th></tr>{metrics_rows}</table>
{gallery("Held-out views (with their own metrics)", test_views)}
{gallery("Training views", train_views)}
</body></html>
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html)
    print("[REPORT] %s (%d views)" % (path, len(test_views) + len(train_views)), flush=True)
