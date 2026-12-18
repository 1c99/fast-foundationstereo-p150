"""The port's own fp32 model (`tt_ffs.model` on `TorchOps`) against the TAO reference on ETH3D scenes, every tap.

    FFS_TAO_ROOT=... FFS_ETH3D=... FFS_CKPT=... python code/scripts/check_host_model.py [scene ...] [--out json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import eth3d  # noqa: E402
import tao_ref  # noqa: E402
from tt_ffs import weights  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402
from tt_ffs.reference.torch_ops import TorchOps  # noqa: E402
from tt_ffs.metrics import pcc, to_ref_layout  # noqa: E402
from tt_ffs.model import FFSNetwork, Taps  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*", default=[eth3d.SPLITS["gate"][0]])
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    ckpt = Path(os.environ["FFS_CKPT"])
    cfg = DEFAULT
    ref, _ = tao_ref.build(ckpt, tao_ref.bp2_config(cfg.max_disp, cfg.iters, cfg.gwc_normalize))
    mine = FFSNetwork(weights.load_state_dict(ckpt), TorchOps(), cfg)
    report = {}
    for name in a.scenes:
        sc = eth3d.load(name)
        left, right, _ = prepare(sc.left, sc.right, cfg.height, cfg.width)
        r = tao_ref.run(ref, left, right, cfg.iters, cfg.disp4)
        taps = Taps(want=True)
        with torch.no_grad():
            mine(left.permute(0, 2, 3, 1), right.permute(0, 2, 3, 1), taps)
        rows = {}
        for stage, rt in r.items():
            mt = to_ref_layout(stage, taps.out[stage])
            assert mt.shape == rt.shape, (stage, mt.shape, rt.shape)
            rows[stage] = {"max_abs": float((mt - rt).abs().max()), "ref_absmax": float(rt.abs().max()),
                           "pcc": pcc(mt, rt)}
            print(f"{name} {stage:12s} max_abs {rows[stage]['max_abs']:.3e} ref_absmax {rows[stage]['ref_absmax']:.3e} "
                  f"pcc {rows[stage]['pcc']:.9f}", flush=True)
        report[name] = rows
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
