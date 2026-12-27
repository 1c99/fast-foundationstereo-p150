"""`FastFoundationStereo`: a rectified stereo pair in, disparity (and optionally depth) out.

    m = FastFoundationStereo.from_pretrained(backend="tt", profile="fast")   # or backend="cpu_fp32"
    out = m.predict(left_rgb_u8, right_rgb_u8)      # out.disparity: float32 [h, w] in pixels of the input
    m.close()

The backend comes from `backend=`, else FFS_BACKEND (default "tt"); the profile from `profile=`, else FFS_PROFILE;
the checkpoint from `weights_path=`, else FFS_WEIGHTS_PATH, else the pinned Hub revision (sha256-checked either way).
The `tt` path imports ttnn only when it is built, and a device failure raises: there is no CPU fallback.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import DEFAULT, WEIGHTS_REVISION
from .host.preprocess import prepare
from .tt.profiles import DEFAULT_PROFILE

BACKENDS = ("tt", "cpu_fp32")


@dataclass
class StereoOutput:
    disparity: np.ndarray                    # [h, w] float32, pixels; h, w the fitted window of the input
    window: tuple[int, int, int, int]        # (y0, x0, h, w) of the input the disparity covers
    timing_ms: dict = field(default_factory=dict)

    def depth(self, fx: float, baseline: float) -> np.ndarray:
        """Depth in the baseline's unit: fx * baseline / disparity, inf where the disparity is not positive."""
        d = self.disparity.astype(np.float64)
        with np.errstate(divide="ignore"):
            return np.where(d > 0, fx * baseline / d, np.inf).astype(np.float32)


class FastFoundationStereo:
    DEFAULT_REVISION = WEIGHTS_REVISION

    def __init__(self, state_dict: dict, backend: str, profile: str, device_id: int = 0, trace: bool = True):
        import torch

        from .model import FFSNetwork

        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        self.backend, self.profile, self.cfg = backend, profile, DEFAULT
        self._torch, self._ctx, self._traced = torch, None, None
        if backend == "cpu_fp32":
            from .reference.torch_ops import TorchOps
            self.ops = TorchOps()
            self.net = FFSNetwork(state_dict, self.ops, self.cfg)
            return
        from .tt.device import open_device
        from .tt.ops import TTOps
        from .tt.profiles import PROFILES

        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r}: expected one of {sorted(PROFILES)}")
        self._ctx = open_device(device_id, trace_region_size=(1 << 28) if trace else 0)
        dev = self._ctx.__enter__()
        try:
            self.ops = TTOps(dev, profile)
            self.net = FFSNetwork(state_dict, self.ops, self.cfg)
            if trace:
                from .tt.traced import TracedFFS
                z = torch.zeros(1, self.cfg.height, self.cfg.width, 3)
                self._traced = TracedFFS(self.net, self.ops)
                self._traced.capture(z, z)
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_pretrained(cls, backend: str | None = None, profile: str | None = None, weights_path: str | None = None,
                        revision: str | None = None, **kw) -> "FastFoundationStereo":
        from . import weights

        backend = backend or os.environ.get("FFS_BACKEND", "tt")
        profile = profile or os.environ.get("FFS_PROFILE", DEFAULT_PROFILE)
        weights_path = weights_path or os.environ.get("FFS_WEIGHTS_PATH")
        path = Path(weights_path) if weights_path else weights.fetch(revision or os.environ.get(
            "TT_MODEL_WEIGHTS_REVISION") or os.environ.get("TT_WEIGHTS_REVISION") or WEIGHTS_REVISION)
        return cls(weights.load_state_dict(path), backend, profile, **kw)

    def predict(self, left: np.ndarray, right: np.ndarray) -> StereoOutput:
        """`left`, `right`: rectified (H, W, 3) uint8 RGB of the same size."""
        torch = self._torch
        t0 = time.perf_counter()
        lt, rt, win = prepare(left, right, self.cfg.height, self.cfg.width)
        lt, rt = lt.permute(0, 2, 3, 1).contiguous(), rt.permute(0, 2, 3, 1).contiguous()
        t1 = time.perf_counter()
        with torch.no_grad():
            if self._traced is not None:
                disp = self._traced(lt, rt)
            else:
                o = self.ops
                disp = o.download(self.net(o.upload(lt), o.upload(rt)))
        t2 = time.perf_counter()
        d = disp.reshape(self.cfg.height, self.cfg.width)[: win.h, : win.w].numpy().astype(np.float32)
        return StereoOutput(d, (win.y0, win.x0, win.h, win.w),
                            {"preprocess": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3, "total": (t2 - t0) * 1e3})

    def close(self):
        if self._traced is not None:
            self._traced.close()
            self._traced = None
        if self._ctx is not None:
            ctx, self._ctx = self._ctx, None
            ctx.__exit__(None, None, None)
