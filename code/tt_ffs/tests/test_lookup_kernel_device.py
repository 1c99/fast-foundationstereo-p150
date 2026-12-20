"""The fused geo-lookup kernel (tt/lookup_kernel.py) against the oracle (reference/lookup_windows.py) on captured
scenes (FFS_GEO_CAP from code/scripts/capture_geo_sources.py: the geo_init sources in the one-page-per-pixel
layout and the 8 disparities of the accurate forward, 2 gate scenes)."""
import os
from pathlib import Path

import pytest
import torch

from tt_ffs.reference import lookup_windows as lw
from tt_ffs.reference.torch_ops import TorchOps
from tt_ffs.tests.test_lookup_kernel_host import device_layout, reorder

CAP = os.environ.get("FFS_GEO_CAP")
K = 2 * lw.RADIUS + 1

pytestmark = [pytest.mark.device,
              pytest.mark.skipif(not CAP or not Path(CAP).is_dir(), reason="needs FFS_GEO_CAP")]


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        yield dev


@pytest.fixture(scope="module")
def scenes():
    return [torch.load(f) for f in sorted(Path(CAP).glob("*.pt"))]


def upload(dev, rec):
    import ttnn
    N = rec["disp"].shape[1]
    return [ttnn.from_torch(t.reshape(1, 1, N, -1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in rec["geo"] + rec["corr"]]


def upload_disp(dev, d):
    import ttnn
    return ttnn.from_torch(d.float().reshape(1, 1, -1, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run(dev, rec, src, d, **kw):
    import ttnn
    from tt_ffs.tt.lookup_kernel import fused_geo_lookup
    N = d.numel()
    out = fused_geo_lookup(upload_disp(dev, d), src, rec["W"], **kw)
    if kw.get("mode") == "stage":
        return ttnn.to_torch(out[0]).reshape(N, -1), ttnn.to_torch(out[1]).reshape(N, -1)
    return ttnn.to_torch(out).reshape(N, -1)


def ulp_key(x):
    """bf16 bits -> an integer that is monotonic in the value, so a difference of 1 is one bf16 ulp."""
    b = x.to(torch.bfloat16).view(torch.int16).int() & 0xFFFF
    return torch.where(b & 0x8000 > 0, 0x8000 - (b & 0x7FFF), 0x8000 + b)


def check_ulp(got, oracle, what):
    """got (bf16 values) within 1 bf16 ulp of the fp32 oracle rounded to bf16; the oracle's exact zeros exactly 0."""
    diff = (ulp_key(got) - ulp_key(oracle)).abs()
    zeros = oracle == 0
    equal = int((diff == 0).sum())
    print(f"{what}: {equal}/{diff.numel()} bit-equal, max ulp {int(diff.max())}, "
          f"{int(zeros.sum())} zero taps, nonzero there {int((got[zeros] != 0).sum())}")
    assert int(diff.max()) <= 1, what
    assert (got[zeros] == 0).all(), what
    return equal


def bits(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


# ---------------------------------------------------------------- M2: reader, block 0, staging rows and fractions
def test_m2_stage_one_block(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        for it in range(rec["disp"].shape[0]):
            d = rec["disp"][it]
            stage, frac = run(device, rec, src, d, mode="stage", nblocks=1, ncores=1)
            want = lw.stage(rec["geo"] + rec["corr"], d, rec["W"])[:32]
            fr = lw.fracs(d, rec["W"])[:32]
            assert bits(stage[:32], want) == 0, (rec["scene"], it)
            got_fr = frac[:32, [0, 32, 64, 96]].contiguous()
            assert int((got_fr.view(torch.int32) != fr.contiguous().view(torch.int32)).sum()) == 0, (rec["scene"], it)


def test_m2_control(device, scenes):
    rec = scenes[0]
    src = upload(device, rec)
    d = rec["disp"][0]
    stage, frac = run(device, rec, src, d, mode="stage", nblocks=1, ncores=1)
    assert bits(stage[:32], lw.stage(rec["geo"] + rec["corr"], d + 1, rec["W"])[:32]) > 0


# ---------------------------------------------------------------- M3: compute, volume level 0, block 0
def test_m3_volume_level0_one_block(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        for it in range(rec["disp"].shape[0]):
            d = rec["disp"][it]
            got = run(device, rec, src, d, nblocks=1, ncores=1)[:32, :288]
            check_ulp(got, lw.lookup(rec["geo"] + rec["corr"], d, rec["W"])[:32, :288], f"{rec['scene']} it{it}")


def synthetic(rec):
    """Sources whose sticks hold distinct values per position and channel, same shapes as the scene's."""
    out = []
    for t in rec["geo"] + rec["corr"]:
        N, P = t.shape[0], t.shape[1] // 32
        v = (torch.arange(P)[:, None] * 0.75 + torch.arange(32)[None] * 0.125 + 1.0).expand(N, P, 32)
        out.append(v.reshape(N, -1).to(torch.bfloat16).contiguous())
    return out


def test_m3_frac_rows(device, scenes):
    rec = dict(scenes[0])
    rec["geo"], rec["corr"] = synthetic(rec)[:2], synthetic(rec)[2:]
    src = upload(device, rec)
    N = rec["disp"].shape[1]
    d = torch.full((N,), 10.0)
    d[:32] += torch.arange(32) / 32
    got = run(device, rec, src, d, nblocks=1, ncores=1)[:32, :288]
    want = lw.lookup(rec["geo"] + rec["corr"], d, rec["W"])[:32, :288]
    assert len({round(float(r), 6) for r in want[:, 0]}) == 32
    check_ulp(got, want, "frac rows")


# ---------------------------------------------------------------- M4: all 640 columns, block 0
def test_m4_all_levels_one_block(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        for it in range(rec["disp"].shape[0]):
            d = rec["disp"][it]
            got = run(device, rec, src, d, nblocks=1, ncores=1)[:32]
            check_ulp(got, lw.lookup(rec["geo"] + rec["corr"], d, rec["W"])[:32], f"{rec['scene']} it{it}")
            assert (got[:, 288 + K:320] == 0).all() and (got[:, 608 + K:] == 0).all()


EDGES = [-20.0, -4.5, -1.0, -0.25, 0.0, 1.0, 5.0, 17.0, 23.0, 45.999, 46.0, 46.99, 47.0, 47.5, 48.0, 48.5,
         52.0, 60.0, 100.0, 22.99, 0.5, 3.75, 2.0 ** -20, -(2.0 ** -20), 95.5, 96.0, 10.0, 31.0, 44.0, 47.999,
         -8.0, 1000.0]


def test_m4_edges(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        d = rec["disp"][0].clone()
        d[:32] = torch.tensor(EDGES)
        got = run(device, rec, src, d, nblocks=1, ncores=1)[:32]
        want = lw.lookup(rec["geo"] + rec["corr"], d, rec["W"])[:32]
        check_ulp(got, want, f"{rec['scene']} edges")
        for p, v in enumerate(EDGES):
            if v - 4 >= 48 or v + 4 < -1:
                assert (got[p, :288] == 0).all(), v
            if v / 2 - 4 >= 24 or v / 2 + 4 < -1:
                assert (got[p, 320:608] == 0).all(), v


# ---------------------------------------------------------------- M5: full grid
def test_m5_full_grid_captured(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        for it in range(rec["disp"].shape[0]):
            d = rec["disp"][it]
            check_ulp(run(device, rec, src, d), lw.lookup(rec["geo"] + rec["corr"], d, rec["W"]),
                      f"{rec['scene']} it{it} full grid")


def test_m5_random(device, scenes):
    rec = scenes[1]
    src = upload(device, rec)
    g = torch.Generator().manual_seed(5)
    for _ in range(3):
        d = torch.rand(rec["disp"].shape[1], generator=g) * 70 - 10
        check_ulp(run(device, rec, src, d), lw.lookup(rec["geo"] + rec["corr"], d, rec["W"]), "random [-10, 60]")


def tent_reference(rec, d):
    """TorchOps.geo_lookup (fp32 `_tent`) on the scene's bf16 sources, in the kernel's 640-column order."""
    N = d.numel()
    geo = [t.float().view(N, -1, 32).transpose(1, 2) for t in rec["geo"]]
    corr = [t.float().view(N, -1, 32)[:, lw.PAD:-lw.PAD, lw.RADIUS] for t in rec["corr"]]
    H, W = N // rec["W"], rec["W"]
    pyr = {"geo": geo, "corr": corr, "shape": (1, H, W)}
    canon = TorchOps().geo_lookup(pyr, d.reshape(1, H, W, 1), lw.RADIUS).reshape(N, -1)
    return reorder(canon, device_layout(32))


def grid_sample_path(dev, rec, src, d):
    """Main's TTOps.geo_lookup (four ttnn.grid_sample calls) on the same sources re-paged to its layout, returned
    in the kernel's 640-column order."""
    import ttnn
    N, W, P = d.numel(), rec["W"], lw.PAD
    dk = torch.arange(-lw.RADIUS, lw.RADIUS + 1, dtype=torch.float32)
    ww = torch.arange(W, dtype=torch.float32).repeat(N // W)
    dt = upload_disp(dev, d)
    tile = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    out = []
    for i in range(2):
        s, L, Wi = 0.5 ** i, rec["L"][i], rec["Wl"][i]
        g = ttnn.reshape(src[i], (N, 1, L, 32))
        c = ttnn.reshape(src[2 + i], (N, 1, Wi + 2 * P, 32))
        a, b = torch.zeros(1, 2 * K), torch.zeros(1, 2 * K)
        a[0, 0::2], b[0, 0::2] = s * 2 / (L - 1), dk * 2 / (L - 1) - 1
        grid = ttnn.add(ttnn.multiply(dt, tile(a)), tile(b))
        grid = ttnn.reshape(ttnn.to_layout(grid, ttnn.ROW_MAJOR_LAYOUT), (N, 1, 1, 2 * K))
        vg = ttnn.grid_sample(g, grid, align_corners=True, batch_output_channels=True)
        out.append(ttnn.to_torch(vg).reshape(N, -1).float())
        span = Wi + 2 * P - 1
        a = torch.tensor([[-s * 2 / span, 0.0]])
        b = torch.zeros(N, 2)
        b[:, 0] = (ww * s + P) * 2 / span - 1
        grid = ttnn.add(ttnn.multiply(dt, tile(a)), tile(b.reshape(1, 1, N, 2)))
        grid = ttnn.reshape(ttnn.to_layout(grid, ttnn.ROW_MAJOR_LAYOUT), (N, 1, 1, 2))
        vc = ttnn.to_torch(ttnn.grid_sample(c, grid, align_corners=True)).reshape(N, 32).float()
        vc[:, K:] = 0
        out.append(vc)
    return torch.cat(out, dim=1)


def test_m5_vs_torch_reference(device, scenes):
    for rec in scenes:
        src = upload(device, rec)
        worst_k, worst_g = 0.0, 0.0
        for it in range(rec["disp"].shape[0]):
            d = rec["disp"][it]
            ref = tent_reference(rec, d)
            torch.testing.assert_close(lw.lookup(rec["geo"] + rec["corr"], d, rec["W"]), ref, rtol=1e-5, atol=1e-5)
            ek = float((run(device, rec, src, d).float() - ref).abs().max())
            eg = float((grid_sample_path(device, rec, src, d) - ref).abs().max())
            print(f"{rec['scene']} it{it}: max abs error vs fp32 _tent, kernel {ek:.3e}, grid_sample {eg:.3e}")
            worst_k, worst_g = max(worst_k, ek), max(worst_g, eg)
        print(f"{rec['scene']}: worst kernel {worst_k:.3e}, worst grid_sample {worst_g:.3e}")
        assert worst_k <= worst_g, (rec["scene"], worst_k, worst_g)
