"""The device model on ETH3D scenes, every stage tap against the port's own fp32 CPU model, with timings.

    FFS_ETH3D=... FFS_CKPT=... flock ~/.p150.lock python code/scripts/device_run.py [scene ...] [--profile P]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import eth3d  # noqa: E402
from tt_ffs import weights  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402
from tt_ffs.reference.torch_ops import TorchOps  # noqa: E402
from tt_ffs.metrics import pcc  # noqa: E402
from tt_ffs.model import FFSNetwork, Taps  # noqa: E402
from tt_ffs.tt.profiles import DEFAULT_PROFILE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*", default=[eth3d.SPLITS["gate"][0]])
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--json")
    a = ap.parse_args()
    import ttnn

    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    torch.set_num_threads(8)
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    cfg = DEFAULT
    host = FFSNetwork(sd, TorchOps(), cfg)
    report = {"profile": a.profile, "scenes": {}}
    with open_device() as dev:
        ops = TTOps(dev, a.profile)
        t0 = time.perf_counter()
        model = FFSNetwork(sd, ops, cfg)
        report["build_s"] = time.perf_counter() - t0
        for name in a.scenes:
            sc = eth3d.load(name)
            left, right, _ = prepare(sc.left, sc.right, cfg.height, cfg.width)
            l_cl, r_cl = left.permute(0, 2, 3, 1), right.permute(0, 2, 3, 1)
            ht = Taps(want=True)
            with torch.no_grad():
                host(l_cl, r_cl, ht)
            rows = {}
            for run in range(2):
                dt = Taps(want=True, sync=(lambda: ttnn.synchronize_device(dev)) if run else None)
                t0 = time.perf_counter()
                model(ops.upload(l_cl), ops.upload(r_cl), dt)
                ttnn.synchronize_device(dev)
                rows[f"run{run}_s"] = time.perf_counter() - t0
            for stage, ref in ht.out.items():
                if stage.startswith("upd_"):
                    continue
                got = ops.download(dt.out[stage])
                rows[stage] = {"pcc": pcc(got, ref.float()),
                               "max_abs": float((got - ref.float().reshape(got.shape)).abs().max())}
                print(f"{name} {stage:12s} pcc {rows[stage]['pcc']:.6f} max_abs {rows[stage]['max_abs']:.4f}", flush=True)
            rows["stage_s"] = dt.times
            rows["host_calls"] = dict(ops.host_calls)
            ops.host_calls.clear()
            print(name, {k: v for k, v in rows.items() if k.endswith("_s") or k == "host_calls"}, flush=True)
            print(json.dumps(dt.times, indent=0), flush=True)
            report["scenes"][name] = rows
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
