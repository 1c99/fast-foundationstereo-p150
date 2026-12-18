"""Host pre-processing shared by the reference, the CPU backend and the device backend.

A pair is fitted to the fixed device size without resampling, so disparities keep their pixel units: a centred crop
when the image is larger, replicate padding on the bottom and right when it is smaller. `Window` records which
pixels of the fitted frame came from the image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class Window:
    """Rows y0:y0+h and columns x0:x0+w of the source image land at [0:h, 0:w] of the fitted frame."""
    y0: int
    x0: int
    h: int
    w: int


def window(src_h: int, src_w: int, height: int, width: int) -> Window:
    h, w = min(src_h, height), min(src_w, width)
    return Window((src_h - h) // 2, (src_w - w) // 2, h, w)


def fit(img: np.ndarray, win: Window, height: int, width: int) -> np.ndarray:
    """Crop `img` (H, W, ...) to `win` and replicate-pad it to (height, width, ...)."""
    out = img[win.y0:win.y0 + win.h, win.x0:win.x0 + win.w]
    pad = [(0, height - win.h), (0, width - win.w)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(out, pad, mode="edge")


def to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB to (1, 3, H, W) float32 in 0..255."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8 RGB, got {rgb_u8.dtype} {rgb_u8.shape}")
    return torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1)[None].float()


def normalize(x: torch.Tensor) -> torch.Tensor:
    """ImageNet normalisation of a 0..255 batch, as the checkpoint was trained with."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype).view(1, 3, 1, 1)
    return (x / 255.0 - mean) / std


def prepare(left: np.ndarray, right: np.ndarray, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor, Window]:
    """A rectified uint8 pair to normalised (1, 3, height, width) float32 tensors and the window they hold."""
    if left.shape != right.shape:
        raise ValueError(f"left {left.shape} and right {right.shape} differ")
    win = window(left.shape[0], left.shape[1], height, width)
    return (normalize(to_tensor(fit(left, win, height, width))),
            normalize(to_tensor(fit(right, win, height, width))), win)
