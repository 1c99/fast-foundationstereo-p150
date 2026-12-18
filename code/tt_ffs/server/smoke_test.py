#!/usr/bin/env python3
"""Smoke test of a running fast-foundationstereo-p150 server. Standard library only.

    python3 code/tt_ffs/server/smoke_test.py --url http://127.0.0.1:20000 --wait 900 --expect-backend tt

Checks: /health ok within --wait seconds; /info and /v1/models answer; /info backend (and --profile when given);
POST /predict of the shipped synthetic pair returns 200 with the documented keys and finite statistics; its
disparity agrees with `synthetic.reference.json` (the fp32 CPU backend): the 30 x 40 block means within
MAX_GRID_ABS_PX on every block, the median within MAX_MEDIAN_ABS_PX; a pair of different sizes returns 400.
Prints one line, PASS or FAIL with every failure; exit code 0 or 1.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "samples"
MAX_GRID_ABS_PX = 1.0
MAX_MEDIAN_ABS_PX = 0.25
REQUIRED = ("model", "backend", "profile", "image", "window", "disparity_stats", "disparity_png16",
            "disparity_scale", "timing_ms")


def read_png16(data: bytes) -> tuple[int, int, list]:
    """Width, height and row-major values of an 8-bit-per-sample-free 16-bit grayscale PNG (as PIL writes it)."""
    pos, chunks = 8, {}
    idat = b""
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            chunks["ihdr"] = body
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    w, h, depth, ctype = struct.unpack(">IIBB", chunks["ihdr"][:10])
    if (depth, ctype) != (16, 0):
        raise ValueError(f"expected 16-bit grayscale, got depth {depth} type {ctype}")
    raw, stride, prev, vals = zlib.decompress(idat), 2 * w, bytearray(2 * w), []
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - 2] if i >= 2 else 0
            b, c = prev[i], (prev[i - 2] if i >= 2 else 0)
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        vals.extend(struct.unpack(f">{w}H", bytes(line)))
        prev = line
    return w, h, vals


def tiny_png(w: int = 4, h: int = 4) -> bytes:
    """A w x h mid-grey 8-bit RGB PNG."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\x00" + b"\x80" * 3 * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def block_means(w: int, h: int, vals: list, scale: float, bh: int = 16, bw: int = 16) -> list:
    out = []
    for by in range(h // bh):
        row = []
        for bx in range(w // bw):
            s = sum(vals[(by * bh + y) * w + bx * bw + x] for y in range(bh) for x in range(bw))
            row.append(s / (bh * bw) / scale)
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("--expect-backend", default="tt", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    fails, report = [], {}
    deadline = time.time() + a.wait
    while True:
        try:
            st, h = client.call(a.url, "/health", timeout=10)
            if st == 200 and h.get("status") == "ok":
                break
            if h.get("status") == "error":
                fails.append(f"health error: {h.get('error')}")
                break
        except OSError:
            pass
        if time.time() > deadline:
            fails.append("server not healthy in time")
            break
        time.sleep(2)
    if not fails:
        st, info = client.call(a.url, "/info")
        report["info"] = {k: info.get(k) for k in ("backend", "profile", "hardware", "boot_ms")}
        if info.get("backend") != a.expect_backend:
            fails.append(f"backend {info.get('backend')} != {a.expect_backend}")
        if a.profile and info.get("profile") != a.profile:
            fails.append(f"profile {info.get('profile')} != {a.profile}")
        if client.call(a.url, "/v1/models")[0] != 200:
            fails.append("/v1/models")
        ref = json.loads((SAMPLES / "synthetic.reference.json").read_text())
        st, body = client.call(a.url, "/predict", client.predict_body(SAMPLES / "synthetic_left.png",
                                                                    SAMPLES / "synthetic_right.png"), timeout=600)
        if st != 200:
            fails.append(f"/predict {st}: {body}")
        else:
            missing = [k for k in REQUIRED if k not in body]
            if missing:
                fails.append(f"missing keys {missing}")
            stats = body.get("disparity_stats", {})
            if not all(isinstance(v, float) and math.isfinite(v) for v in stats.values()):
                fails.append(f"non-finite stats {stats}")
            w, h, vals = read_png16(base64.b64decode(body["disparity_png16"]))
            grid = block_means(w, h, vals, body["disparity_scale"])
            want = ref["disparity_grid_16x16_mean"]
            worst = max(abs(g - r) for gr, rr in zip(grid, want) for g, r in zip(gr, rr))
            med = abs(stats.get("median", float("nan")) - ref["disparity_stats"]["median"])
            report["predict"] = {"grid_max_abs_px": worst, "median_abs_px": med, "timing_ms": body.get("timing_ms")}
            if not worst <= MAX_GRID_ABS_PX:
                fails.append(f"block means differ by {worst:.3f} px > {MAX_GRID_ABS_PX}")
            if not med <= MAX_MEDIAN_ABS_PX:
                fails.append(f"median differs by {med:.3f} px > {MAX_MEDIAN_ABS_PX}")
        bad = client.predict_body(SAMPLES / "synthetic_left.png", SAMPLES / "synthetic_right.png")
        bad["right"] = base64.b64encode(tiny_png()).decode()
        st, _ = client.call(a.url, "/predict", bad)
        report["mismatched_pair_status"] = st
        if st != 400:
            fails.append(f"mismatched pair gave {st}, not 400")
    report["result"] = "FAIL" if fails else "PASS"
    report["failures"] = fails
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(("FAIL " + "; ".join(fails)) if fails else f"PASS {json.dumps(report.get('predict', {}))}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
