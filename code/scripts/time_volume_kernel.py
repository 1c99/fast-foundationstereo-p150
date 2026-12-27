"""Time the fused cost-volume kernel alone, on the captured inputs of the first file in FFS_VOL_CAP
(code/scripts/capture_volume_inputs.py).

    python -m tracy -r -p --no-web-server -o DIR code/scripts/time_volume_kernel.py profile
    python code/scripts/time_volume_kernel.py summarize DIR/.logs OUT.json
    python code/scripts/time_volume_kernel.py trace OUT.json

5 warm-ups, then 50 samples. profile: the device profiler's kernel durations of each generic_op, read back every 5
runs. trace: the host wall time of ttnn.execute_trace(blocking=True) of one traced generic_op, and of one traced
TTOps.cost_volume (the ttnn row preparation and the kernel), profiler off.
"""
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "scripts")]

from time_lookup_kernel import SAMPLES, WARMUP, cmd_summarize, stats  # noqa: E402


def inputs(dev):
    """(TTOps, the cost_volume inputs as DTs and ints, the fused_cost_volume arguments of that call)."""
    from tt_ffs.tt import ops as ops_mod
    rec = torch.load(sorted(Path(os.environ["FFS_VOL_CAP"]).glob("*.pt"))[0])
    ops = ops_mod.TTOps(dev, rec["profile"])
    import ttnn
    args = (*(ops.upload(rec[k], ttnn.bfloat16) for k in ("fl", "fr", "pl", "pr")), rec["maxdisp"], rec["groups"])
    seen, kernel = [], ops_mod.fused_cost_volume
    ops_mod.fused_cost_volume = lambda *a: seen.append(a)
    ops.cost_volume(*args)
    ops_mod.fused_cost_volume = kernel
    return ops, args, seen[0]


def cmd_profile():
    import ttnn
    from tt_ffs.tt.volume_kernel import fused_cost_volume
    dev = ttnn.open_device(device_id=0)
    try:
        _, _, kargs = inputs(dev)
        ttnn.ReadDeviceProfiler(dev)
        for i in range(WARMUP + SAMPLES):
            fused_cost_volume(*kargs).deallocate()
            ttnn.synchronize_device(dev)
            if i % 5 == 4:
                ttnn.ReadDeviceProfiler(dev)
        ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)


def traced_ms(dev, fn):
    import ttnn
    fn()
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ms = []
    for _ in range(WARMUP + SAMPLES):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ms.append((time.perf_counter() - t0) * 1e3)
    ttnn.release_trace(dev, tid)
    return stats(ms[WARMUP:])


def cmd_trace(out_json):
    import json
    import ttnn
    from tt_ffs.tt.volume_kernel import fused_cost_volume
    dev = ttnn.open_device(device_id=0, trace_region_size=1 << 26)
    try:
        ops, args, kargs = inputs(dev)
        res = {"method": f"host wall time of ttnn.execute_trace(blocking=True), {WARMUP} warm-ups dropped, "
               f"{SAMPLES} samples", "kernel_wall_ms": traced_ms(dev, lambda: fused_cost_volume(*kargs)),
               "cost_volume_wall_ms": traced_ms(dev, lambda: ops.cost_volume(*args))}
    finally:
        ttnn.close_device(dev)
    Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"profile": cmd_profile, "summarize": cmd_summarize, "trace": cmd_trace}[cmd](*rest)
