"""Speed on the p150 (docs/GATES_PREREG.md section 4) and the trace == eager check.

    FFS_ETH3D=... FFS_CKPT=... flock ~/.p150.lock python code/scripts/bench.py [--profile P ...] [--n 20]

Per profile: capture the forward as a trace; on every gate-split scene compare the traced disparity with the eager
one bit for bit; then time 20 replays after 3 warm-ups, device only (inputs already on the device) and end to end
(uint8 pair -> pre-processing -> upload -> replay -> read-back).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "code")]

import eth3d  # noqa: E402
from tt_ffs import weights  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402
from tt_ffs.model import FFSNetwork  # noqa: E402

EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x"


def summary(ms):
    return {"n": len(ms), "median": statistics.median(ms), "min": min(ms), "max": max(ms),
            "mean": statistics.fmean(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()
    import subprocess

    import ttnn

    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps
    from tt_ffs.tt.traced import TracedFFS

    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    scenes = [eth3d.load(n) for n in eth3d.SPLITS["gate"]]
    pairs = []
    for sc in scenes:
        l, r, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
        pairs.append((l.permute(0, 2, 3, 1).contiguous(), r.permute(0, 2, 3, 1).contiguous()))
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "input": f"{DEFAULT.height}x{DEFAULT.width}", "iters": DEFAULT.iters, "profiles": {}}
    with open_device(trace_region_size=1 << 28) as dev:
        for profile in a.profile or ("accurate", "fast"):
            ops = TTOps(dev, profile)
            net = FFSNetwork(sd, ops, DEFAULT)
            tr = TracedFFS(net, ops)
            tr.capture(*pairs[0])
            eq = {}
            for name, (l, r) in zip(eth3d.SPLITS["gate"], pairs):
                eager = tr.eager(l, r)
                traced = tr(l, r)
                eq[name] = {"bitwise_equal": bool(torch.equal(eager, traced)),
                            "max_abs": float((eager - traced).abs().max())}
            l, r = pairs[0]
            tr.write_inputs(l, r)
            dev_ms = []
            for i in range(a.warmup + a.n):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                tr.replay(blocking=True)
                ttnn.synchronize_device(dev)
                if i >= a.warmup:
                    dev_ms.append((time.perf_counter() - t0) * 1e3)
            e2e_ms = []
            sc = scenes[0]
            for i in range(a.warmup + a.n):
                t0 = time.perf_counter()
                lt, rt, win = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
                tr(lt.permute(0, 2, 3, 1).contiguous(), rt.permute(0, 2, 3, 1).contiguous())
                if i >= a.warmup:
                    e2e_ms.append((time.perf_counter() - t0) * 1e3)
            tr.close()
            record["profiles"][profile] = {
                "trace_equals_eager": all(v["bitwise_equal"] for v in eq.values()), "trace_check": eq,
                "device_ms": summary(dev_ms), "end_to_end_ms": summary(e2e_ms), "host_ops": sorted(ops.host_calls)}
            print(profile, json.dumps({k: v for k, v in record["profiles"][profile].items() if k != "trace_check"}),
                  flush=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "bench.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
