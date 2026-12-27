"""Device op profile of the forward (one profile, gate scene 0), for speed work.

    FFS_ETH3D=... FFS_CKPT=... flock ~/.p150.lock python -m tracy -r -p --no-web-server -o <dir> \
        code/scripts/profile_ops.py [--profile accurate] [--replays 2]
    python code/scripts/profile_ops.py --summarize <dir>/.logs [--out summary.json]

One eager forward compiles every program and fills the constant caches; then `--replays` eager forwards run with a
tracy signpost before each and a device-profiler read-back every `--every` TTOps calls (the per-core profiler
buffers hold a limited number of programs; one read at the end of a traced replay kept only 2 of about 3,000 ops).
Device kernel durations are the same programs the trace replays, so the summary of the last forward (by op code,
by model stage, and the slowest single ops) attributes the traced time; host dispatch gaps are not part of a traced
replay and are left out. Not a speed number: bench.py gives those.

Stages: the network methods and backend composites in `STAGES` emit a `stage:<path>` signpost on entry and the
enclosing path on exit; an op belongs to the innermost stage it ran in ("other" outside all of them). Each op also
carries the bytes of its input and output tensors (padded shapes), so copy ops give a measured DRAM bandwidth.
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

from tt_ffs.tt.profiles import DEFAULT_PROFILE  # noqa: E402

# (owner, attribute) -> stage name. "net" is the FFSNetwork instance, "ops" the TTOps instance.
STAGES = (
    ("net", "features", "backbone"),
    ("ops", "gwc_volume", "gwc_volume"),
    ("ops", "concat_volume", "concat_volume"),
    ("net", "cost_filter", "cost_filter"),
    ("net", "_gate", "feat_gate"),
    ("net", "p32_up", "deconv3d"),
    ("net", "p16_up", "deconv3d"),
    ("net", "c1_up", "deconv3d"),
    ("ops", "disparity_attention", "disparity_attention"),
    ("ops", "trilinear_x4", "trilinear_x4"),
    ("net", "classifier", "classifier"),
    ("ops", "soft_argmin", "soft_argmin"),
    ("ops", "geo_init", "geo_init"),
    ("ops", "geo_lookup", "geo_lookup"),
    ("net", "update", "update"),
    ("ops", "context_upsample", "context_upsample"),
)

# Op codes that only move or re-lay data (no arithmetic on values).
DATA_MOVEMENT = {
    "TilizeDeviceOperation", "TilizeWithValPaddingDeviceOperation", "UntilizeDeviceOperation",
    "UntilizeCodegenDeviceOperation", "UntilizeWithUnpaddingDeviceOperation", "ReshapeViewDeviceOperation",
    "PermuteDeviceOperation", "TransposeDeviceOperation", "PadDeviceOperation", "ConcatDeviceOperation",
    "SliceDeviceOperation", "SliceWriteDeviceOperation", "InterleavedToShardedDeviceOperation",
    "ShardedToInterleavedDeviceOperation", "MoveDeviceOperation", "FillPadDeviceOperation", "Fold",
    "HaloDeviceOperation", "CopyDeviceOperation", "TypecastDeviceOperation",
}
DTYPE_BYTES = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0, "UINT8": 1.0,
               "BFLOAT8_B": 1088 / 1024, "BFLOAT4_B": 576 / 1024}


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
        path = ["other"]
        for owner, attr, stage in STAGES:
            obj = net if owner == "net" else ops
            f = getattr(obj, attr)

            def staged(*a, _f=f, _s=stage, **k):
                path.append(_s if path[-1] == "other" else f"{path[-1]}/{_s}")
                signpost(f"stage:{path[-1]}")
                try:
                    return _f(*a, **k)
                finally:
                    path.pop()
                    signpost(f"stage:{path[-1]}")
            setattr(obj, attr, staged)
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


def _tensor_bytes(t: dict) -> float:
    n = 1
    for v in t.get("shape", {}).values():
        m = re.match(r"(\d+)(?:\[(\d+)\])?", str(v))
        n *= int(m.group(2) or m.group(1)) if m else 1
    return n * DTYPE_BYTES.get(t.get("dtype", ""), 2.0)


def _shapes(ts: list) -> list:
    return ["x".join(re.match(r"\d+", str(v)).group(0) for v in t.get("shape", {}).values()) + f":{t.get('dtype')}"
            for t in ts]


def _records(lines: list):
    """Yield ('signpost', name) and ('op', name, global_call_count, attrs) in file order. Tracy writes an op's
    attributes and tensors only the first time its program hash appears; later records reuse them by hash."""
    seen = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        s = re.match(r"`TT_SIGNPOST: (.*?)`", line)
        if s:
            yield ("signpost", s.group(1))
            i += 1
            continue
        m = re.match(r'`TT_DNN_DEVICE_OP: "(\w+)", (\d+), \d+, \w+, (\d+)', line)
        if not m:
            i += 1
            continue
        body, j = [], i + 1
        if line.rstrip().endswith("->"):
            while j < len(lines) and not lines[j].startswith("}`"):
                body.append(lines[j])
                j += 1
            body.append("}")
            j += 1
        try:
            attrs = json.loads("\n".join(body)) if body else seen.get(m.group(2), {})
        except json.JSONDecodeError:
            attrs = {}
        seen.setdefault(m.group(2), attrs)
        yield ("op", m.group(1), int(m.group(3)), attrs)
        i = j


def summarize(logs: Path, top: int = 40) -> dict:
    """`logs` is the tracy `.logs` folder of the run. The host op list after the last `forward` signpost
    (tracy_ops_data.csv) is joined by global call count with the device records (cpp_device_perf_report.csv); the
    report step of `python -m tracy -r` itself stops on programs the compile forward overflowed, which is why this
    reads the raw files."""
    lines = (logs / "tracy_ops_data.csv").read_text().split("\n")
    marks = [i for i, line in enumerate(lines) if "TT_SIGNPOST: forward" in line]
    records = list(_records(lines))
    start = sum(1 for _ in _records(lines[:marks[-1] + 1]))
    dev = {int(x["GLOBAL CALL COUNT"]): x for x in csv.DictReader(open(logs / "cpp_device_perf_report.csv"))}
    stage, ops, missing = "other", [], 0
    for rec in records[start:]:
        if rec[0] == "signpost":
            if rec[1].startswith("stage:"):
                stage = rec[1][len("stage:"):]
            continue
        _, name, gid, attrs = rec
        x = dev.get(gid)
        if x is None:
            missing += 1
            continue
        ins, outs = attrs.get("input_tensors", []), attrs.get("output_tensors", [])
        ops.append({"index": len(ops), "op": name, "stage": stage, "top": stage.split("/")[0],
                    "kernel_us": round((_num(x["DEVICE KERNEL DURATION [ns]"]) or 0.0) / 1e3, 2),
                    "cores": x.get("CORE COUNT"), "dm": name in DATA_MOVEMENT,
                    "bytes": round(sum(map(_tensor_bytes, ins)) + sum(map(_tensor_bytes, outs))),
                    "in": _shapes(ins), "out": _shapes(outs)})
    total = sum(o["kernel_us"] for o in ops)

    def table(key):
        by = defaultdict(lambda: {"count": 0, "us": 0.0, "dm_us": 0.0, "bytes": 0})
        for o in ops:
            v = by[key(o)]
            v["count"] += 1
            v["us"] += o["kernel_us"]
            v["dm_us"] += o["kernel_us"] if o["dm"] else 0.0
            v["bytes"] += o["bytes"]
        return [{"key": k, "count": v["count"], "kernel_ms": round(v["us"] / 1e3, 3),
                 "share": round(v["us"] / total, 4), "data_movement_ms": round(v["dm_us"] / 1e3, 3),
                 "mb_moved": round(v["bytes"] / 1e6, 1),
                 "gb_per_s": round(v["bytes"] / (v["us"] * 1e3), 1) if v["us"] else None}
                for k, v in sorted(by.items(), key=lambda kv: -kv[1]["us"])]
    dm_us = sum(o["kernel_us"] for o in ops if o["dm"])
    return {"scope": lines[marks[-1]].split(";")[0].strip("`"), "n_ops": len(ops), "missing_device_records": missing,
            "kernel_ms": round(total / 1e3, 3), "data_movement_ms": round(dm_us / 1e3, 3),
            "data_movement_share": round(dm_us / total, 4) if total else None,
            "by_op_code": table(lambda o: o["op"]), "by_stage": table(lambda o: o["top"]),
            "by_stage_path": table(lambda o: o["stage"]), "by_stage_op": table(lambda o: f"{o['stage']} | {o['op']}"),
            "slowest_ops": sorted(ops, key=lambda v: -v["kernel_us"])[:top], "ops": ops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--summarize", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.summarize:
        s = summarize(a.summarize)
        if a.out:
            a.out.write_text(json.dumps(s, indent=1) + "\n")
        brief = {k: v for k, v in s.items() if k not in ("ops", "slowest_ops", "by_stage_op", "by_op_code")}
        print(json.dumps(brief | {"by_op_code": s["by_op_code"][:15], "slowest_ops": s["slowest_ops"][:10]}, indent=1))
        return
    run(a.profile, a.replays, a.every)


if __name__ == "__main__":
    main()
