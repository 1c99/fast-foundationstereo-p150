"""Capture the real lookup sources and disparities of the TT forward, the inputs of the fused geo-lookup kernel's
device test and timing script (FFS_GEO_CAP).

    FFS_ETH3D=... FFS_CKPT=... python code/scripts/capture_geo_sources.py OUT_DIR [N_SCENES]

Runs the `accurate` forward on the first gate scenes and saves, per scene, the geo_init sources in the
one-page-per-pixel layout the kernel reads (volume [N, D_l * 32], correlation [N, (W_l + 10) * 32], bf16) and the
disparity passed to each of the 8 geo_lookup calls ([8, N] fp32).
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / "scripts"), str(ROOT / "code")]


def main():
    import ttnn

    import eth3d
    from tt_ffs import weights
    from tt_ffs.config import DEFAULT
    from tt_ffs.host.preprocess import prepare
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    out = Path(sys.argv[1])
    n_scenes = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    out.mkdir(parents=True, exist_ok=True)
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    with open_device() as dev:
        ops = TTOps(dev, "accurate")
        net = FFSNetwork(sd, ops, DEFAULT)
        lookup = ops.geo_lookup
        for name in eth3d.SPLITS["gate"][:n_scenes]:
            sc = eth3d.load(name)
            l, r, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
            l, r = (t.permute(0, 2, 3, 1).contiguous() for t in (l, r))
            rec = {"disp": []}

            def spy(pyr, disp, radius):
                B, H, W = pyr["shape"]
                N = B * H * W
                if "geo" not in rec:
                    rec.update(H=H, W=W, L=list(pyr["L"]), Wl=list(pyr["W"]), radius=radius,
                               dtypes=[str(t.dtype) for t in pyr["geo"] + pyr["corr"]],
                               shapes=[list(t.shape) for t in pyr["geo"] + pyr["corr"]])
                    assert all(t.dtype == ttnn.bfloat16 for t in pyr["geo"] + pyr["corr"]), rec["dtypes"]
                    rec["geo"] = [ttnn.to_torch(g).reshape(N, -1).contiguous() for g in pyr["geo"]]
                    rec["corr"] = [ttnn.to_torch(c).reshape(N, -1).contiguous() for c in pyr["corr"]]
                rec.setdefault("disp_dtype", str(disp.t.dtype))
                d = ttnn.to_torch(ttnn.reshape(disp.t, (1, 1, N, 1)))
                rec["disp"].append(d.reshape(N).float().clone())
                return lookup(pyr, disp, radius)

            ops.geo_lookup = spy
            ops.download(net(ops.upload(l), ops.upload(r)))
            rec["disp"] = torch.stack(rec["disp"])
            rec["scene"] = name
            print(name, {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in rec.items()
                         if k not in ("geo", "corr")},
                  [tuple(g.shape) for g in rec["geo"]], [tuple(c.shape) for c in rec["corr"]],
                  "finite", bool(torch.isfinite(rec["disp"]).all()), flush=True)
            torch.save(rec, out / f"{name}.pt")


if __name__ == "__main__":
    main()
