"""Host-only three-product bf16 split emulation of the front (a host oracle for `front="split"`; nothing is scored).

Run after diag_hybrid.py cpu-front:

    python code/scripts/diag_split_front.py OUT scene ... [--parts device|all]

FFS_CKPT, FFS_ETH3D and FFS_CODE as in diag_hybrid.py (FFS_CODE is read before any port module is imported).
`--parts device` (default) splits the layers the device splits: those built while the model is in its "backbone"
part (backbone, cost filtering, classifier). `--parts all` also splits the context convs and attention, which the
device keeps bf16. Either way the composite ops (cost volume, attention, soft-argmin) stay exact fp32 here, and the
products of the bf16 halves are exact, not the card's HiFi4 arithmetic: this is a best case for the split path.
Run it on gate-split or fresh scenes only, never as a check of a frozen held-out scene.

Grafted 2026-12-24 from the Codex arm (arena/fast-foundationstereo-p150-codex, ce12a1b); import order fixed and
`--parts` added.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(os.environ.get("FFS_CODE", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(CODE / "scripts"), str(CODE)]

from tt_ffs.reference.torch_ops import ACTS, TorchOps  # noqa: E402


def split_bf16(x):
    """Return fp32 tensors containing rounded bf16 high and residual values."""
    x = x.float()
    hi = x.to(torch.bfloat16).float()
    lo = (x - hi).to(torch.bfloat16).float()
    return hi, lo


class SplitFrontOps(TorchOps):
    """Approximate front layers with three products; weights are split once. With `parts="device"` only layers
    built while the model is in its "backbone" part are split, as `TTOps._split_layer` does."""

    def __init__(self, parts: str = "all"):
        super().__init__()
        assert parts in ("all", "device"), parts
        self.parts, self.part = parts, "backbone"

    def begin(self, part: str):
        self.part = part

    def _layer(self, factory, w, b, *args, act=None, **kwargs):
        if self.parts == "device" and self.part != "backbone":
            return factory(w, b, *args, act=act, **kwargs)
        wh, wl = split_bf16(w)
        hh = factory(wh, b, *args, act=None, **kwargs)
        hl = factory(wl, None, *args, act=None, **kwargs)
        lh = factory(wh, None, *args, act=None, **kwargs)

        def run(x):
            xh, xl = split_bf16(x)
            return ACTS[act](hh(xh) + hl(xh) + lh(xl))
        return run

    def conv2d(self, w, b=None, stride=1, padding=0, groups=1, act=None):
        return self._layer(super().conv2d, w, b, stride, padding, groups, act=act)

    def deconv2d(self, w, b=None, stride=2, padding=1, act=None):
        return self._layer(super().deconv2d, w, b, stride, padding, act=act)

    def conv3d(self, w, b=None, stride=1, padding=0, act=None):
        return self._layer(super().conv3d, w, b, stride, padding, act=act)

    def deconv3d(self, w, b=None, stride=2, padding=1, output_padding=0, act=None):
        return self._layer(super().deconv3d, w, b, stride, padding, output_padding, act=act)

    def linear(self, w, b=None, act=None):
        return self._layer(super().linear, w, b, act=act)


def main():
    from diag_hybrid import CFG, FFSNetwork, _d, front, refine, scene_inputs, weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--parts", choices=("device", "all"), default="device")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    host = TorchOps()
    host_model = FFSNetwork(sd, host, CFG)
    split = SplitFrontOps(args.parts)
    split_model = FFSNetwork(sd, split, CFG)
    boxes = {"electro_2s": (232, 275, 255, 294)}                 # gate split; frozen held-out boxes left out
    rows = {}
    for scene in args.scenes:
        left, right, win = scene_inputs(scene)
        reference_front = torch.load(args.out / f"{scene}.cpu_front.pt", map_location="cpu")
        reference = torch.load(args.out / f"{scene}.run.cpu_full.pt", map_location="cpu")
        with torch.no_grad():
            result_front = front(split_model, split, left, right)
            disp, _ = refine(host_model, host, result_front)
        expected = reference["disp"].reshape(480, 640).numpy()[:win.h, :win.w]
        error = disp.reshape(480, 640).numpy()[:win.h, :win.w] - expected
        row = {"parts": args.parts, "final_d": _d(error + expected, expected), "n_gt3": int((np.abs(error) > 3).sum()),
               "front_tensor_d": {k: _d(result_front[k].numpy(), reference_front[k].numpy())
                                  for k in ("geo", "fl0", "disp0", "net0", "inp")}}
        if scene in boxes:
            y0, y1, x0, x1 = boxes[scene]
            q = (slice(y0 // 4, y1 // 4 + 1), slice(x0 // 4, x1 // 4 + 1))
            row["box_init_mean_err"] = float((result_front["disp0"] - reference_front["disp0"])[0, ..., 0][q].mean())
            row["box_full_mean_err"] = float(error[y0:y1 + 1, x0:x1 + 1].mean())
        rows[scene] = row
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
