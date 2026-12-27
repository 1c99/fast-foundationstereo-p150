"""Every stage tap of the device model on gate scenes, saved to one file, or compared bit for bit with a saved file.

    FFS_ETH3D=... FFS_CKPT=... flock ~/.p150.lock python code/scripts/dump_taps.py --out taps.pt [--profile P] [scene ...]
    python code/scripts/dump_taps.py --compare a.pt b.pt

A layout or scheduling change that claims to be bit-identical proves it here: the same scenes on the old and the new
code, then `--compare` prints, per tap, the fraction of equal elements, the largest absolute difference and the
largest difference in bf16 ulps. The compare step needs no device.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("FFS_CODE", HERE.parent))     # another checkout's code/ dir, for an A/B of two trees
sys.path[:0] = [str(CODE / "scripts"), str(CODE)]

from tt_ffs.tt.profiles import DEFAULT_PROFILE  # noqa: E402


def ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    ia = a.bfloat16().contiguous().view(torch.int16).int()
    ib = b.bfloat16().contiguous().view(torch.int16).int()
    return int((ia - ib).abs().max())


def compare(pa: Path, pb: Path) -> int:
    A, B = torch.load(pa), torch.load(pb)
    worst = 0
    for scene in A:
        for tap, a in A[scene].items():
            b = B.get(scene, {}).get(tap)
            if b is None:
                print(f"{scene} {tap:14s} missing in {pb}")
                worst = max(worst, 1)
                continue
            if a.shape != b.shape:
                print(f"{scene} {tap:14s} shape {tuple(a.shape)} vs {tuple(b.shape)}")
                worst = max(worst, 1)
                continue
            eq = float((a == b).float().mean())
            mad = float((a - b).abs().max())
            ulps = ulp_diff(a, b) if mad else 0
            worst = max(worst, 0 if eq == 1.0 else 1)
            print(f"{scene} {tap:14s} equal {eq:.6f}  max_abs {mad:.6g}  max_ulp {ulps}")
    print("ALL_BIT_IDENTICAL" if worst == 0 else "DIFFERENCES_FOUND")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    import eth3d
    from tt_ffs import weights
    from tt_ffs.config import DEFAULT
    from tt_ffs.host.preprocess import prepare
    from tt_ffs.model import FFSNetwork, Taps
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    scenes = a.scenes or eth3d.SPLITS["gate"][:2]
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    out = {}
    with open_device() as dev:
        ops = TTOps(dev, a.profile)
        model = FFSNetwork(sd, ops, DEFAULT)
        for name in scenes:
            sc = eth3d.load(name)
            left, right, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
            taps = Taps(want=True)
            model(ops.upload(left.permute(0, 2, 3, 1)), ops.upload(right.permute(0, 2, 3, 1)), taps)
            out[name] = {tap: ops.download(v).clone() for tap, v in taps.out.items()}
            print(name, {k: tuple(v.shape) for k, v in out[name].items()}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
