"""Time the row-major eltwise kernel alone on a cost volume [1, D, H, W, C] bf16 of random data, against the ttnn ops
it replaces. SHAPE is D,H,W,C, e.g. 48,120,160,32 (the full-resolution volume, 59 MB).

    python -m tracy -r -p --no-web-server -o DIR code/scripts/time_rm_eltwise.py profile SHAPE MODE [MODE ...]
    python code/scripts/time_rm_eltwise.py summarize DIR/.logs OUT.json SHAPE MODE [MODE ...]

MODE is an rm_eltwise mode (copy, relu, leaky, gate, add, add_relu) or a ttnn baseline (ttnn_tilize, ttnn_untilize,
ttnn_relu, ttnn_leaky, ttnn_gate, ttnn_add: the TILE ops on the same volume). Per mode 5 warm-ups, then 50 samples:
the device profiler's kernel duration of each program of the mode, read back every 5 runs.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code")]

WARMUP, SAMPLES = 5, 50


def parse(shape):
    return (1,) + tuple(int(v) for v in shape.split(","))


def cmd_profile(shape, *modes):
    import ttnn
    from tt_ffs.tt.rm_eltwise import rm_eltwise
    dev = ttnn.open_device(device_id=0)
    SHAPE = parse(shape)
    D, HW, C = SHAPE[1], SHAPE[2] * SHAPE[3], SHAPE[4]
    try:
        torch.manual_seed(0)
        up = lambda t, layout: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=dev,  # noqa: E731
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
        xh, yh, gh = torch.randn(SHAPE), torch.randn(SHAPE), torch.rand(1, 1, HW, C)
        x, y, g = up(xh, ttnn.ROW_MAJOR_LAYOUT), up(yh, ttnn.ROW_MAJOR_LAYOUT), up(gh, ttnn.ROW_MAJOR_LAYOUT)
        xt, yt = up(xh.reshape(1, 1, -1, C), ttnn.TILE_LAYOUT), up(yh.reshape(1, 1, -1, C), ttnn.TILE_LAYOUT)
        gt = up(gh, ttnn.TILE_LAYOUT)
        x4 = ttnn.reshape(xt, (1, D, HW, C))
        dram = ttnn.DRAM_MEMORY_CONFIG
        runs = {
            "ttnn_tilize": lambda: ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=dram),
            "ttnn_untilize": lambda: ttnn.to_layout(xt, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram),
            "ttnn_relu": lambda: ttnn.relu(xt),
            "ttnn_leaky": lambda: ttnn.leaky_relu(xt, negative_slope=0.01),
            "ttnn_gate": lambda: ttnn.multiply(x4, gt, memory_config=dram),
            "ttnn_add": lambda: ttnn.add(xt, yt, memory_config=dram),
            "gate": lambda: rm_eltwise(x, "gate", g),
            "add": lambda: rm_eltwise(x, "add", y),
            "add_relu": lambda: rm_eltwise(x, "add_relu", y),
        }
        ttnn.ReadDeviceProfiler(dev)
        for mode in modes:
            run = runs.get(mode, lambda mode=mode: rm_eltwise(x, mode))
            for i in range(WARMUP + SAMPLES):
                run().deallocate()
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


def cmd_summarize(logs, out_json, shape, *modes):
    logs = Path(logs)
    rows = list(csv.DictReader(open(logs / "cpp_device_perf_report.csv")))
    rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
    per = len(rows) // len(modes)
    assert per * len(modes) == len(rows) and per % (WARMUP + SAMPLES) == 0, (len(rows), modes)
    progs = per // (WARMUP + SAMPLES)
    res = {"shape": parse(shape), "modes": {},
           "method": f"device profiler kernel durations, {WARMUP} warm-ups dropped, {SAMPLES} samples; "
           "kernel_ms sums the programs of one call"}
    for k, mode in enumerate(modes):
        mine = rows[k * per:(k + 1) * per][WARMUP * progs:]
        col = lambda c: stats([sum(float(r[c]) for r in mine[i:i + progs]) / 1e6  # noqa: E731
                               for i in range(0, len(mine), progs)])
        res["modes"][mode] = {"ops": sorted({r["OP NAME"] for r in mine}),
                              "kernel_ms": col("DEVICE KERNEL DURATION [ns]"),
                              "ncrisc_reader_ms": col("DEVICE NCRISC KERNEL DURATION [ns]"),
                              "brisc_writer_ms": col("DEVICE BRISC KERNEL DURATION [ns]"),
                              "trisc1_math_ms": col("DEVICE TRISC1 KERNEL DURATION [ns]"),
                              "cores": sorted({r["CORE COUNT"] for r in mine})}
    Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
    for mode, r in res["modes"].items():
        print(f"{mode:14s} kernel {r['kernel_ms']['median']:.3f} ms  reader {r['ncrisc_reader_ms']['median']:.3f}  "
              f"writer {r['brisc_writer_ms']['median']:.3f}  math {r['trisc1_math_ms']['median']:.3f}  "
              f"cores {r['cores']}  {r['ops']}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"profile": cmd_profile, "summarize": cmd_summarize}[cmd](*args)
