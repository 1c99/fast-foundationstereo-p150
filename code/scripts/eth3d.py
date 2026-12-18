"""ETH3D two-view training scenes: the pre-registered splits (docs/GATES_PREREG.md section 2) and the readers.

The data is read from $FFS_ETH3D (the extracted two_view_training.7z and two_view_training_gt.7z). No image, ground
truth or derived image is committed; only metrics are.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SCENES = (
    "delivery_area_1l", "delivery_area_1s", "delivery_area_2l", "delivery_area_2s", "delivery_area_3l",
    "delivery_area_3s", "electro_1l", "electro_1s", "electro_2l", "electro_2s", "electro_3l", "electro_3s",
    "facade_1s", "forest_1s", "forest_2s", "playground_1l", "playground_1s", "playground_2l", "playground_2s",
    "playground_3l", "playground_3s", "terrace_1s", "terrace_2s", "terrains_1l", "terrains_1s", "terrains_2l",
    "terrains_2s",
)
SPLITS = {"gate": SCENES[0::3], "heldout": SCENES[1::3]}


@dataclass(frozen=True)
class Scene:
    name: str
    left: np.ndarray        # (H, W, 3) uint8
    right: np.ndarray
    gt: np.ndarray          # (H, W) float32 disparity in pixels; inf where unknown
    nocc: np.ndarray        # (H, W) bool, non-occluded pixels with ground truth


def root() -> Path:
    r = os.environ.get("FFS_ETH3D")
    if not r:
        raise SystemExit("set FFS_ETH3D to the extracted ETH3D two-view training directory")
    return Path(r)


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"{path}: not a PFM file")
        w, h = map(int, re.findall(r"\d+", f.readline().decode()))
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, dtype="<f4" if scale < 0 else ">f4")
    shape = (h, w, 3) if header == "PF" else (h, w)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def load(name: str) -> Scene:
    d = root() / name
    rgb = lambda p: np.asarray(Image.open(p).convert("RGB"))
    gt = read_pfm(d / "disp0GT.pfm")
    nocc = (np.asarray(Image.open(d / "mask0nocc.png")) == 255) & np.isfinite(gt)
    return Scene(name, rgb(d / "im0.png"), rgb(d / "im1.png"), gt, nocc)
