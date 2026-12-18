"""Write the shipped sample: a synthetic rectified stereo pair with known disparity, made here from seeded noise.

    python code/scripts/make_samples.py              # samples/synthetic_left.png, _right.png, _disp_gt.png
    python code/scripts/make_samples.py --reference  # synthetic.reference.json of the existing PNGs, fp32 CPU (FFS_CKPT)

The scene is three fronto-parallel layers over a ground plane whose disparity grows towards the bottom: a box at
36 px, a disc at 24 px, a bar at 18 px. Each layer carries its own texture, so both views are exact renderings of the
same surfaces. No third-party image is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "tt_ffs" / "samples"
H, W = 480, 640
DISP_PNG_SCALE = 64


def _texture(rng, h, w):
    """Smooth multi-scale noise in 0..1, RGB."""
    out = np.zeros((h, w, 3))
    for scale, amp in ((64, 1.0), (16, 0.6), (4, 0.4), (1, 0.25)):
        small = rng.random((h // scale + 2, w // scale + 2, 3))
        img = np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((w + 2 * scale, h + 2 * scale),
                                                                                  Image.BICUBIC), np.float64) / 255
        out += amp * img[:h, :w]
    out -= out.min()
    return out / out.max()


def _sample(tex, y, u):
    """Bilinear lookup of tex at rows y (int) and fractional columns u."""
    u0 = np.floor(u).astype(int)
    a = (u - u0)[..., None]
    u0 = np.clip(u0, 0, tex.shape[1] - 2)
    return (1 - a) * tex[y, u0] + a * tex[y, u0 + 1]


def render(seed: int = 7):
    rng = np.random.default_rng(seed)
    pad = 64
    yy, xx = np.mgrid[0:H, 0:W]
    ground = 6.0 + 10.0 * yy / (H - 1)                     # disparity of the ground plane per row
    layers = [  # (disparity map over the left image, mask over the left image), back to front
        (ground, np.ones((H, W), bool)),
        (np.full((H, W), 18.0), (np.abs(yy - 120) < 20) & (xx > 60) & (xx < 580)),
        (np.full((H, W), 24.0), (yy - 300) ** 2 + (xx - 200) ** 2 < 90 ** 2),
        (np.full((H, W), 36.0), (np.abs(yy - 300) < 80) & (np.abs(xx - 470) < 90)),
    ]
    texs = [_texture(rng, H, W + 2 * pad) for _ in layers]
    left = np.zeros((H, W, 3))
    right = np.zeros((H, W, 3))
    gt = np.zeros((H, W))
    zr = np.full((H, W), -1.0)
    for (d, m), tex in zip(layers, texs):
        left[m] = _sample(tex, yy, xx + pad)[m]
        gt[m] = d[m]
        # the right view at column xr shows the layer point at left column xr + d
        xl = xx + d
        inside = (xl >= 0) & (xl <= W - 1)
        mr = np.zeros((H, W), bool)
        xi = np.clip(np.rint(xl).astype(int), 0, W - 1)
        mr[inside] = m[yy[inside], xi[inside]]
        front = mr & (d >= zr)
        right[front] = _sample(tex, yy, xl + pad)[front]
        zr[front] = d[front]
    to8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    return to8(left), to8(right), gt.astype(np.float32)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    paths = {"left": SAMPLES / "synthetic_left.png", "right": SAMPLES / "synthetic_right.png",
             "disp_gt": SAMPLES / "synthetic_disp_gt.png"}
    if not a.reference:
        left, right, gt = render()
        Image.fromarray(left).save(paths["left"])
        Image.fromarray(right).save(paths["right"])
        Image.fromarray(np.rint(gt * DISP_PNG_SCALE).astype(np.uint16)).save(paths["disp_gt"])
        print({k: sha256(p) for k, p in paths.items()})
        return
    left = np.asarray(Image.open(paths["left"]).convert("RGB"))
    right = np.asarray(Image.open(paths["right"]).convert("RGB"))
    gt = np.asarray(Image.open(paths["disp_gt"]), np.float32) / DISP_PNG_SCALE
    sys.path.insert(0, str(HERE.parent))
    import torch

    from tt_ffs.api import FastFoundationStereo
    from tt_ffs.metrics import ground_truth_rows

    torch.set_num_threads(8)
    m = FastFoundationStereo.from_pretrained(backend="cpu_fp32", weights_path=os.environ["FFS_CKPT"])
    out = m.predict(left, right)
    d = out.disparity
    grid = d.reshape(30, 16, 40, 16).mean(axis=(1, 3))
    occl_free = np.ones_like(gt, bool)
    from tt_ffs._vendor.tt_med_common import refmanifest
    host = refmanifest.host_env()
    ref = {"backend": "cpu_fp32", "host": {k: host[k] for k in ("label", "cpu", "torch", "aten_cpu_capability",
                                                                  "torch_threads", "deviations")}, "files": {k: {"name": p.name, "sha256": sha256(p)} for k, p in paths.items()},
           "window": list(out.window), "disparity_scale": DISP_PNG_SCALE,
           "disparity_stats": {"min": float(d.min()), "max": float(d.max()), "mean": float(d.mean()),
                               "median": float(np.median(d))},
           "disparity_grid_16x16_mean": np.round(grid, 4).tolist(),
           "vs_synthetic_ground_truth": ground_truth_rows(d, gt, occl_free)}
    (SAMPLES / "synthetic.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
    print(ref["disparity_stats"], ref["vs_synthetic_ground_truth"])


if __name__ == "__main__":
    main()
