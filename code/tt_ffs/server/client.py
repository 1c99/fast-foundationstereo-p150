#!/usr/bin/env python3
"""Minimal client of a running fast-foundationstereo-p150 server. Standard library only.

    python3 code/tt_ffs/server/client.py LEFT.png RIGHT.png [--url http://127.0.0.1:20000] [--fx F --baseline B]
        [--out disparity.png]

Prints the response without the disparity image; `--out` writes the 16-bit disparity PNG (value = disparity * scale).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def call(url: str, path: str, body: dict | None = None, timeout: float = 120.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def predict_body(left: Path, right: Path, fx: float | None = None, baseline: float | None = None) -> dict:
    body = {"left": base64.b64encode(Path(left).read_bytes()).decode(),
            "right": base64.b64encode(Path(right).read_bytes()).decode()}
    if fx is not None:
        body.update(fx=fx, baseline=baseline)
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--fx", type=float)
    ap.add_argument("--baseline", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    status, body = call(a.url, "/predict", predict_body(a.left, a.right, a.fx, a.baseline))
    png = body.pop("disparity_png16", None)
    if png and a.out:
        a.out.write_bytes(base64.b64decode(png))
    print(status, json.dumps(body, indent=1))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
