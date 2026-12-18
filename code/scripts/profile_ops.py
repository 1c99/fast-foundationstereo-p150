"""Device op profile of the forward (one profile, gate scene 0), for speed work.

    FFS_ETH3D=... FFS_CKPT=... flock ~/.p150.lock python -m tracy -r -p --no-web-server -o <dir> \
        code/scripts/profile_ops.py [--profile accurate] [--replays 2]
    python code/scripts/profile_ops.py --summarize <dir>/.logs [--out summary.json]

One eager forward compiles every program and fills the constant caches; then `--replays` eager forwards run with a
tracy signpost before each and a device-profiler read-back every `--every` TTOps calls (the per-core profiler
buffers hold a limited number of programs; one read at the end of a traced replay kept only 2 of about 3,000 ops).
Device kernel durations are the same programs the trace replays, so the summary of the last forward (by op code,
and the slowest single ops) attributes the traced time; host dispatch gaps are not part of a traced replay and
are left out. Not a speed number: bench.py gives those.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "code")]


def run(profile: str, replays: int, every: int) -> None:
    import ttnn

    import eth3d
    from tt_ffs import weights
    from tt_ffs.config import DEFAULT
    from tt_ffs.host.preprocess import prepare
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    sc = eth3d.load(eth3d.SPLITS["gate"][0])
    l, r, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
    l, r = (t.permute(0, 2, 3, 1).contiguous() for t in (l, r))
    with open_device() as dev:
        ops = TTOps(dev, profile)
        net = FFSNetwork(sd, ops, DEFAULT)
        ops.download(net(ops.upload(l), ops.upload(r)))   # compile and fill the constant caches
        ttnn.ReadDeviceProfiler(dev)
        # The per-core profiler buffers hold a limited number of programs: read them back every `every` TTOps calls.
        calls = [0]
        for name in [n for n in dir(TTOps) if not n.startswith("_") and callable(getattr(TTOps, n))]:
            if name in ("sync", "begin", "upload", "download"):
                continue
            f = getattr(ops, name)

            def wrapped(*a, _f=f, **k):
                calls[0] += 1
                if calls[0] % every == 0:
                    ttnn.ReadDeviceProfiler(dev)
                return _f(*a, **k)
            setattr(ops, name, wrapped)
        for i in range(replays):
            ttnn.ReadDeviceProfiler(dev)
            signpost(f"forward{i}")
            ops.download(net(ops.upload(l), ops.upload(r)))
            ttnn.ReadDeviceProfiler(dev)
    print("profiled", profile, "eager forwards", replays, "TTOps calls", calls[0], flush=True)


def signpost(name):
    try:
        from tracy import signpost as sp
        sp(name)
    except Exception:
        pass


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarize(logs: Path, top: int = 25) -> dict:
    """`logs` is the tracy `.logs` folder of the run. The host op list after the last `forward` signpost
    (tracy_ops_data.csv) is joined by global call count with the device records (cpp_device_perf_report.csv); the
    report step of `python -m tracy -r` itself stops on programs the compile forward overflowed, which is why this
    reads the raw files."""
    lines = (logs / "tracy_ops_data.csv").read_text().split("\n")
    marks = [i for i, line in enumerate(lines) if "TT_SIGNPOST: forward" in line]
    host = []
    for line in lines[marks[-1] + 1:]:
        m = re.match(r'`TT_DNN_DEVICE_OP: "(\w+)", \d+, \d+, \w+, (\d+)', line)
        if m:
            host.append((m.group(1), int(m.group(2))))
    dev = {int(x["GLOBAL CALL COUNT"]): x for x in csv.DictReader(open(logs / "cpp_device_perf_report.csv"))}
    by = defaultdict(lambda: {"count": 0, "kernel_ns": 0.0})
    ops, missing = [], 0
    for idx, (name, gid) in enumerate(host):
        x = dev.get(gid)
        if x is None:
            missing += 1
            continue
        d = _num(x["DEVICE KERNEL DURATION [ns]"]) or 0.0
        by[name]["count"] += 1
        by[name]["kernel_ns"] += d
        ops.append({"index": idx, "op": name, "kernel_us": round(d / 1e3, 1), "cores": x.get("CORE COUNT")})
    total = sum(v["kernel_ns"] for v in by.values())
    table = [{"op": k, "count": v["count"], "kernel_ms": round(v["kernel_ns"] / 1e6, 3),
              "share": round(v["kernel_ns"] / total, 4) if total else None}
             for k, v in sorted(by.items(), key=lambda kv: -kv[1]["kernel_ns"])]
    return {"scope": lines[marks[-1]].split(";")[0].strip("`"), "n_ops": len(host), "missing_device_records": missing,
            "kernel_ms": round(total / 1e6, 3), "by_op_code": table,
            "slowest_ops": sorted(ops, key=lambda v: -v["kernel_us"])[:top]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--summarize", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.summarize:
        s = summarize(a.summarize)
        text = json.dumps(s, indent=1) + "\n"
        if a.out:
            a.out.write_text(text)
        print(json.dumps({k: v for k, v in s.items() if k != "slowest_ops"} | {"by_op_code": s["by_op_code"][:15],
                          "slowest_ops": s["slowest_ops"][:10]}, indent=1))
        return
    run(a.profile, a.replays, a.every)


if __name__ == "__main__":
    main()
