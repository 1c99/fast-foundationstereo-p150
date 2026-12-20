"""The fused geo-lookup oracle (reference/lookup_windows.py) on the host."""
import pytest
import torch

from tt_ffs.reference import lookup_windows as lw
from tt_ffs.reference.torch_ops import TorchOps

K = 2 * lw.RADIUS + 1


def pixel_pages(pyr):
    """TorchOps.geo_init's pyramid -> [vol0, vol1, corr0, corr1] in the kernel's one-page-per-pixel layout."""
    vols, corrs = [], []
    for g in pyr["geo"]:
        N, C, L = g.shape
        page = torch.zeros(N, L, 32)
        page[:, :, :C] = g.transpose(1, 2)
        vols.append(page.reshape(N, L * 32))
    for c in pyr["corr"]:
        N, Wl = c.shape
        img = torch.zeros(N, Wl + 2 * lw.PAD, 32)
        for p in range(Wl + 2 * lw.PAD):
            for k in range(K):
                j = p - lw.PAD + k - lw.RADIUS
                if 0 <= j < Wl:
                    img[:, p, k] = c[:, j]
        corrs.append(img.reshape(N, -1))
    return vols + corrs


def device_layout(C, levels=2):
    """TTOps.lookup_layout without ttnn: per level the volume taps tap-major over 32 channels, then the K
    correlation taps padded to 32 columns; entries are canonical channels, -1 for a zero pad."""
    out, base = [], 0
    for _ in range(levels):
        for k in range(K):
            out += [base + c * K + k if c < C else -1 for c in range(32)]
        base += C * K
        out += [base + k if k < K else -1 for k in range(32)]
        base += K
    return out


def reorder(canonical, layout):
    idx = torch.tensor(layout)
    return torch.where(idx[None] >= 0, canonical[:, idx.clamp(min=0)], torch.zeros(()))


def small_pyramid(seed=0, H=4, W=16, D=48, C=28):
    g = torch.Generator().manual_seed(seed)
    geo = torch.randn(1, D, H, W, C, generator=g)
    fl, fr = torch.randn(1, H, W, 24, generator=g), torch.randn(1, H, W, 24, generator=g)
    return TorchOps().geo_init(geo, fl, fr, 2), W


def test_example_matches_guide():
    N, L = 32, 48
    v = torch.zeros(N, L, 32)
    v[:, :, 0] = 10 * (torch.arange(L) + 1).float()
    u = 0.5 * (v[:, 0::2] + v[:, 1::2])
    corr = [torch.zeros(N, (W + 10) * 32) for W in (32, 16)]
    out = lw.lookup([v.reshape(N, -1), u.reshape(N, -1)] + corr, torch.full((N,), 2.3), 32)
    got = [out[0, k * 32].item() for k in (0, 1, 2, 4)] + [out[0, 320 + 4 * 32].item()]
    assert got == pytest.approx([0.0, 3.0, 13.0, 33.0, 38.0], abs=1e-5)


def test_matches_tent():
    pyr, W = small_pyramid()
    N = pyr["geo"][0].shape[0]
    g = torch.Generator().manual_seed(1)
    d = torch.cat([torch.rand(N - 8, generator=g) * 60 - 6,
                   torch.tensor([0.0, 1.0, -0.5, 46.999, 47.0, 23.5, -4.0, 51.0])])
    ref = TorchOps().geo_lookup(pyr, d.reshape(1, 4, W, 1), lw.RADIUS).reshape(N, -1)
    got = lw.lookup(pixel_pages(pyr), d, W)
    want = reorder(ref, device_layout(pyr["geo"][0].shape[1]))
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_zero_padding():
    pyr, W = small_pyramid(2)
    N = pyr["geo"][0].shape[0]
    pages = pixel_pages(pyr)
    for v in (-20.0, 100.0):
        out = lw.lookup(pages, torch.full((N,), v), W)
        vol = torch.cat([out[:, :288], out[:, 320:608]], dim=1)
        assert (vol == 0).all(), v
    out = lw.lookup(pages, torch.full((N,), 3.0), W)
    assert (out[:, 288 + K:320] == 0).all() and (out[:, 608 + K:] == 0).all()


def test_layout_is_permutation_plus_pads():
    pyr, _ = small_pyramid()
    C = pyr["geo"][0].shape[1]
    lay = device_layout(C)
    real = [i for i in lay if i >= 0]
    assert len(lay) == 640
    assert sorted(real) == list(range(2 * (C * K + K)))


def test_ttops_layout_matches():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.ops import TTOps
    assert TTOps.lookup_layout(None, 28, K, 2) == device_layout(28)
