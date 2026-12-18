"""Render the shipped synthetic pair, its ground-truth disparity and this package's disparity side by side.

  FFS_BACKEND=tt python code/scripts/make_demo.py [--out media/synthetic_disparity.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tt_ffs.api import FastFoundationStereo  # noqa: E402
from tt_ffs.samples import DIR  # noqa: E402


def colour(d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    v = np.clip((d - lo) / (hi - lo), 0, 1)
    return (np.stack([v, 1 - np.abs(2 * v - 1), 1 - v], -1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parents[1] / "media" / "synthetic_disparity.png"))
    a = ap.parse_args()
    left = np.asarray(Image.open(DIR / "synthetic_left.png").convert("RGB"))
    right = np.asarray(Image.open(DIR / "synthetic_right.png").convert("RGB"))
    gt = np.asarray(Image.open(DIR / "synthetic_disp_gt.png"), np.float32) / 64
    m = FastFoundationStereo.from_pretrained()
    d = m.predict(left, right).disparity
    m.close()
    lo, hi = float(gt.min()), float(gt.max())
    strip = np.concatenate([left, colour(gt, lo, hi), colour(d, lo, hi)], axis=1)
    Image.fromarray(strip).resize((strip.shape[1] // 2, strip.shape[0] // 2), Image.BILINEAR).save(a.out)
    print("saved", a.out, m.backend, m.profile)


if __name__ == "__main__":
    main()
