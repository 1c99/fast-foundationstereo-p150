"""The fused cost-volume oracle (reference/volume_oracle.py) on the host."""
import torch

from tt_ffs.reference import volume_oracle as vo
from tt_ffs.reference.torch_ops import TorchOps

C, G, P = 64, 8, 12


def inputs(seed=0, H=3, W=64):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, H, W, c, generator=g) for c in (C, C, P, P)]


def test_gx_columns_sum_the_right_channels():
    gx = vo.gx_matrix(C, G, P)
    assert gx.shape == (C + 64, 32)
    x = torch.randn(5, C + 64)
    y = x @ gx
    for g in range(G):
        torch.testing.assert_close(y[:, g], x[:, g * 8:(g + 1) * 8].sum(1))
    torch.testing.assert_close(y[:, G:G + P], x[:, C + 32:C + 32 + P])
    torch.testing.assert_close(y[:, G + P:], x[:, C:C + P])
    assert gx.sum() == C + 2 * P


def test_rows_layout():
    l, r, pl, pr = (torch.randn(4, c) for c in (C, C, P, P))
    lx, rx = vo.rows(l, r, pl, pr)
    assert lx.shape == rx.shape == (4, C + 64)
    assert torch.equal(lx[:, :C], l) and (lx[:, C:C + 32] == 1).all() and torch.equal(lx[:, C + 32:C + 32 + P], pl)
    assert torch.equal(rx[:, :C], r) and torch.equal(rx[:, C:C + P], pr) and (rx[:, C + 32:] == 1).all()
    assert (lx[:, C + 32 + P:] == 0).all() and (rx[:, C + P:C + 32] == 0).all()
    pad = vo.pad_row(C)
    assert (pad[C + 32:] == 1).all() and pad.sum() == 32


def test_oracle_matches_torch_ops():
    o = TorchOps()
    for normalize in (True, False):
        fl, fr, pl, pr = inputs(1)
        want = o.cost_volume(fl, fr, pl, pr, 48, G, normalize)
        got = vo.volume(fl, fr, pl, pr, 48, G, normalize)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_left_edge_keeps_left_projection():
    fl, fr, pl, pr = inputs(2)
    v = vo.volume(fl, fr, pl, pr, 48, G)
    d, x = 40, 10
    assert (v[0, d, :, x, :G] == 0).all() and (v[0, d, :, x, G + P:] == 0).all()
    torch.testing.assert_close(v[0, d, :, x, G:G + P], pl[0, :, x])
