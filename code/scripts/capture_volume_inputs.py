"""Capture the real cost-volume inputs of the TT forward and today's per-disparity ttnn volume, the inputs of the
fused cost-volume kernel's device test and timing script (FFS_VOL_CAP).

    FFS_ETH3D=... FFS_CKPT=... python code/scripts/capture_volume_inputs.py OUT_DIR [N_SCENES]

For each profile (accurate, fast) and the first gate scenes, runs the forward up to the cost volume and saves
`{profile}_{scene}.pt`: fl, fr [1, H, W, C] and pl, pr [1, H, W, P] (bf16, the device values), and vol, the
[D * H * W, groups + 2P] bf16 output of gwc_volume + concat_volume + cat on those inputs.
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / "scripts"), str(ROOT / "code")]


class Captured(Exception):
    pass


def main():
    import ttnn

    import eth3d
    from tt_ffs import weights
    from tt_ffs.config import DEFAULT
    from tt_ffs.host.preprocess import prepare
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps
    from tt_ffs.tt.profiles import PROFILES

    out = Path(sys.argv[1])
    n_scenes = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    out.mkdir(parents=True, exist_ok=True)
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    raw = lambda x: ttnn.to_torch(x.t).reshape(-1, x.t.shape[-1])[:, :x.c].reshape(x.shape).to(torch.bfloat16)
    with open_device() as dev:
        for profile in ("accurate", "fast"):
            # the fused kernel serves the bf16 front: capture that front's inputs in both profiles
            ops = TTOps(dev, replace(PROFILES[profile], front="bf16"))
            net = FFSNetwork(sd, ops, DEFAULT)
            for name in eth3d.SPLITS["gate"][:n_scenes]:
                sc = eth3d.load(name)
                l, r, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
                l, r = (t.permute(0, 2, 3, 1).contiguous() for t in (l, r))
                rec = {"scene": name, "profile": profile}

                def spy(fl, fr, pl, pr, maxdisp, groups, normalize=True, shift=0):
                    assert shift == 0 and normalize
                    vol = ops.cat([ops.gwc_volume(fl, fr, maxdisp, groups, normalize, shift),
                                   ops.concat_volume(pl, pr, maxdisp)])
                    rec.update(fl=raw(fl), fr=raw(fr), pl=raw(pl), pr=raw(pr), maxdisp=maxdisp, groups=groups,
                               vol=ttnn.to_torch(vol.t).reshape(-1, vol.c).to(torch.bfloat16))
                    raise Captured

                ops.cost_volume = spy
                try:
                    net(ops.upload(l), ops.upload(r))
                except Captured:
                    pass
                print(profile, name, {k: tuple(v.shape) for k, v in rec.items() if torch.is_tensor(v)}, flush=True)
                torch.save(rec, out / f"{profile}_{name}.pt")


if __name__ == "__main__":
    main()
