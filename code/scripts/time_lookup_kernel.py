"""Time the fused geo-lookup kernel alone, on the captured sources and disparities of the first scene in FFS_GEO_CAP
(code/scripts/capture_geo_sources.py).

    python -m tracy -r -p --no-web-server -o DIR code/scripts/time_lookup_kernel.py profile
    python code/scripts/time_lookup_kernel.py summarize DIR/.logs OUT.json
    python code/scripts/time_lookup_kernel.py trace OUT.json

5 warm-ups, then 50 samples; sample i uses the disparity of iteration i % 8, copied into one fixed device tensor before
the program. profile: the device profiler's kernel durations of each generic_op, read back every 5 runs. trace: the
host wall time of ttnn.execute_trace(blocking=True) of one traced program, profiler off.
"""
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code")]

WARMUP, SAMPLES = 5, 50


def inputs(dev):
    import ttnn
    rec = torch.load(sorted(Path(os.environ["FFS_GEO_CAP"]).glob("*.pt"))[0])
    N = rec["disp"].shape[1]
    src = [ttnn.from_torch(t.reshape(1, 1, N, -1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in rec["geo"] + rec["corr"]]
    hosts = [ttnn.from_torch(d.reshape(1, 1, N, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for d in rec["disp"]]
    disp = hosts[0].to(dev, ttnn.DRAM_MEMORY_CONFIG)
    return rec, src, hosts, disp


def cmd_profile():
    import ttnn
    from tt_ffs.tt.lookup_kernel import fused_geo_lookup
    dev = ttnn.open_device(device_id=0)
    try:
        rec, src, hosts, disp = inputs(dev)
        ttnn.ReadDeviceProfiler(dev)
        for i in range(WARMUP + SAMPLES):
            ttnn.copy_host_to_device_tensor(hosts[i % len(hosts)], disp)
            fused_geo_lookup(disp, src, rec["W"])
            ttnn.synchronize_device(dev)
            if i % 5 == 4:
                ttnn.ReadDeviceProfiler(dev)
        ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)


def stats(v):
    s = sorted(v)
    q = statistics.quantiles(s, n=10, method="inclusive")
    return {"n": len(s), "median": statistics.median(s), "p10": q[0], "p90": q[-1], "min": s[0], "max": s[-1]}


def cmd_summarize(logs, out_json):
    logs = Path(logs)
    head = (logs / "profile_log_device.csv").open().readline().strip()
    rows = [r for r in csv.DictReader(open(logs / "cpp_device_perf_report.csv")) if "Generic" in r["OP NAME"]]
    rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
    assert len(rows) == WARMUP + SAMPLES, len(rows)
    mine = rows[WARMUP:]
    col = lambda c: stats([float(r[c]) / 1e6 for r in mine])  # noqa: E731
    res = {"profiler_header": head,
           "method": f"device profiler kernel durations of the generic_op, {WARMUP} warm-ups dropped, {SAMPLES} samples",
           "kernel_ms": col("DEVICE KERNEL DURATION [ns]"), "ncrisc_reader_ms": col("DEVICE NCRISC KERNEL DURATION [ns]"),
           "brisc_writer_ms": col("DEVICE BRISC KERNEL DURATION [ns]"),
           "trisc0_unpack_ms": col("DEVICE TRISC0 KERNEL DURATION [ns]"),
           "trisc1_math_ms": col("DEVICE TRISC1 KERNEL DURATION [ns]"),
           "trisc2_pack_ms": col("DEVICE TRISC2 KERNEL DURATION [ns]"),
           "cores": sorted({r["CORE COUNT"] for r in mine})}
    Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def cmd_trace(out_json):
    import ttnn
    from tt_ffs.tt.lookup_kernel import fused_geo_lookup
    dev = ttnn.open_device(device_id=0, trace_region_size=1 << 24)
    try:
        rec, src, hosts, disp = inputs(dev)
        fused_geo_lookup(disp, src, rec["W"])
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        fused_geo_lookup(disp, src, rec["W"])
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ms = []
        for i in range(WARMUP + SAMPLES):
            ttnn.copy_host_to_device_tensor(hosts[i % len(hosts)], disp)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ms.append((time.perf_counter() - t0) * 1e3)
        ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)
    res = {"method": f"host wall time of ttnn.execute_trace(blocking=True) of one generic_op, {WARMUP} warm-ups "
           f"dropped, {SAMPLES} samples", "wall_ms": stats(ms[WARMUP:])}
    Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"profile": cmd_profile, "summarize": cmd_summarize, "trace": cmd_trace}[cmd](*args)
