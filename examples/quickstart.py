"""Disparity (and depth) for the shipped synthetic pair, or for any rectified pair, and a colour render.

  FFS_BACKEND=tt python examples/quickstart.py [LEFT RIGHT] [--fx F --baseline B] [--out disparity.png]
"""

import argparse
import json

import numpy as np
from PIL import Image

from tt_ffs.api import FastFoundationStereo
from tt_ffs.samples import DIR

ap = argparse.ArgumentParser()
ap.add_argument("pair", nargs="*", default=[str(DIR / "synthetic_left.png"), str(DIR / "synthetic_right.png")])
ap.add_argument("--fx", type=float)
ap.add_argument("--baseline", type=float)
ap.add_argument("--out", default="disparity.png")
a = ap.parse_args()

left, right = (np.asarray(Image.open(p).convert("RGB")) for p in a.pair)
m = FastFoundationStereo.from_pretrained()
out = m.predict(left, right)
d = out.disparity
info = {"backend": m.backend, "profile": m.profile, "window": out.window, "disparity_px": {
    "min": float(d.min()), "median": float(np.median(d)), "max": float(d.max())},
    "timing_ms": {k: round(v, 1) for k, v in out.timing_ms.items()}}
if a.fx:
    z = out.depth(a.fx, a.baseline)
    info["depth_median"] = float(np.median(z[np.isfinite(z)]))
print(json.dumps(info))
v = np.clip((d - d.min()) / max(1e-6, float(d.max() - d.min())), 0, 1)
Image.fromarray((np.stack([v, 1 - np.abs(2 * v - 1), 1 - v], -1) * 255).astype(np.uint8)).save(a.out)
m.close()
print("saved", a.out)
