"""The fused cost-volume kernel (TTOps.cost_volume, tt/volume_kernel.py) against today's per-disparity ttnn path on
captured scenes (FFS_VOL_CAP from code/scripts/capture_volume_inputs.py: the forward's volume inputs and today's
volume, accurate and fast profiles, 2 gate scenes)."""
import os
from pathlib import Path

import pytest
import torch

from tt_ffs.reference import volume_oracle as vo
from tt_ffs.reference.torch_ops import TorchOps
from tt_ffs.tests.test_lookup_kernel_device import ulp_key

CAP = os.environ.get("FFS_VOL_CAP")
FILES = sorted(Path(CAP).glob("*.pt")) if CAP and Path(CAP).is_dir() else []

pytestmark = [pytest.mark.device, pytest.mark.skipif(not FILES, reason="needs FFS_VOL_CAP")]


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        yield dev


def kernel_volume(dev, rec):
    import ttnn
    from tt_ffs.tt.ops import TTOps
    ops = TTOps(dev, rec["profile"])
    # bf16 inputs take the fused kernel (the split profile's fp32 features keep the per-disparity path)
    vol = ops.cost_volume(*(ops.upload(rec[k], ttnn.bfloat16) for k in ("fl", "fr", "pl", "pr")), rec["maxdisp"],
                          rec["groups"])
    return ttnn.to_torch(vol.t).reshape(-1, vol.c).to(torch.bfloat16)


@pytest.mark.parametrize("f", FILES, ids=[f.stem for f in FILES])
def test_kernel_matches_today(device, f):
    rec = torch.load(f)
    got, want = kernel_volume(device, rec), rec["vol"]
    G, D = rec["groups"], rec["maxdisp"]
    _, H, W, _ = rec["fl"].shape
    gb, wb = got.view(torch.int16), want.view(torch.int16)
    assert torch.equal(gb[:, G:], wb[:, G:]), "concat columns bit-identical"
    ulp = (ulp_key(got[:, :G]) - ulp_key(want[:, :G])).abs()
    equal = float((gb[:, :G] == wb[:, :G]).float().mean())
    x = torch.arange(got.shape[0]) % W
    edge = x < D
    edge_eq = bool(torch.equal(gb[edge], wb[edge]))
    ref = TorchOps().cost_volume(*(rec[k].float() for k in ("fl", "fr", "pl", "pr")), D, G).reshape(-1, got.shape[1])
    err = lambda v, sl: float((v[:, sl].float() - ref[:, sl]).abs().max())
    print(f"{f.stem}: gwc bit-equal {equal:.6f}, max ulp {int(ulp.max())}, left-edge rows bit-equal {edge_eq}; "
          f"max abs vs fp32 torch: gwc kernel {err(got, slice(0, G)):.6g} today {err(want, slice(0, G)):.6g}, "
          f"concat kernel {err(got, slice(G, None)):.6g} today {err(want, slice(G, None)):.6g}")
    assert int(ulp.max()) <= 1 and equal > 0.999
    assert edge_eq


def test_shifted_oracle_mismatches(device):
    rec = torch.load(FILES[0])
    got = kernel_volume(device, rec).float()
    D, G = rec["maxdisp"], rec["groups"]
    oracle = vo.volume(*(rec[k] for k in ("fl", "fr", "pl", "pr")), D + 1, G).reshape(D + 1, -1, got.shape[1])
    n = oracle.shape[1]
    same = (got.reshape(D, n, -1) - oracle[:D]).abs().max()
    shifted = (got.reshape(D, n, -1) - oracle[1:]).abs().max()
    print(f"kernel vs oracle at d: {float(same):.6g}, at d + 1: {float(shifted):.6g}")
    assert same < 0.02 and shifted > 0.1
