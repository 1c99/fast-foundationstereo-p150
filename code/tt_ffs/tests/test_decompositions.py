import pytest
import torch
import torch.nn.functional as F

from tt_ffs.host import decompositions as dec
from tt_ffs.reference.torch_ops import TorchOps


@pytest.mark.parametrize("k,p,op", [(4, 1, 0), (3, 1, 1)])
def test_deconv3d_by_phases_matches_torch(k, p, op):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 5, 3, 4, 6, generator=g, dtype=torch.float64)
    w = torch.randn(5, 7, k, k, k, generator=g, dtype=torch.float64)
    b = torch.randn(7, generator=g, dtype=torch.float64)
    ref = F.conv_transpose3d(x, w, b, stride=2, padding=p, output_padding=op)
    got = dec.deconv3d_by_phases(x, w, b, p, op)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [(5, 7), (8, 6)])
def test_deconv2d_by_phases_matches_torch(n):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 5, *n, generator=g, dtype=torch.float64)
    w = torch.randn(5, 7, 4, 4, generator=g, dtype=torch.float64)
    b = torch.randn(7, generator=g, dtype=torch.float64)
    ref = F.conv_transpose2d(x, w, b, stride=2, padding=1)
    got = dec.deconv2d_by_phases(x, w, b, 1, 0)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)


def test_split_host_halves_are_bf16_and_recover_the_tensor():
    x = torch.randn(1000, generator=torch.Generator().manual_seed(2)) * 7
    hi, lo = dec.split_host(x)
    for t in (hi, lo):
        assert torch.equal(t, t.bfloat16().float())
    assert float(((hi + lo).double() - x.double()).abs().div(x.double().abs()).max()) < 2.0 ** -15


@pytest.mark.parametrize("groups", [1, 4])
def test_dense_conv_weights_equal_the_grouped_conv(groups):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 8, 5, 6, generator=g, dtype=torch.float64)
    w = torch.randn(12, 8 // groups, 3, 3, generator=g)
    dense = dec.dense_conv_weights(w, groups).double()
    torch.testing.assert_close(F.conv2d(x, dense, padding=1), F.conv2d(x, w.double(), padding=1, groups=groups),
                               rtol=1e-12, atol=1e-12)


def test_linear_weights_times_split_input_is_the_linear():
    """[hi | hi | lo] @ [W_hi; W_lo; W_hi] = x @ W up to the dropped lo * lo terms."""
    g = torch.Generator().manual_seed(4)
    x, w = torch.randn(20, 48, generator=g), torch.randn(5, 48, generator=g)
    k = 64
    pad = torch.zeros(20, k)
    pad[:, :48] = x
    hi, lo = dec.split_host(pad)
    got = torch.cat([hi, hi, lo], dim=1).double() @ dec.linear_weights(w).double()
    ref = x.double() @ w.double().t()
    assert float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()) < 1e-4


def test_patch_linear_equals_the_stride_is_kernel_conv3d():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 8, 12, 16, 6, generator=g, dtype=torch.float64)
    w = torch.randn(5, 6, 4, 4, 4, generator=g, dtype=torch.float64)
    ref = F.conv3d(x.permute(0, 4, 1, 2, 3), w, stride=4).permute(0, 2, 3, 4, 1)
    got = (dec.patches(x, (4, 4, 4)) @ dec.patch_weights(w).t()).reshape(ref.shape)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)


def test_split_blocking_fits_the_sweep_and_leaves_bf16_blocking():
    from tt_ffs.tt.blocking import conv3d_blocking
    assert conv3d_blocking(32, 32, (3, 3, 3), (48, 120, 160)) == (32, 32, 8, 8, 16)
    assert conv3d_blocking(32, 32, (3, 3, 3), (48, 120, 160), split_operands=True) == (32, 32, 2, 4, 16)
    assert conv3d_blocking(320, 320, (1, 3, 3), (1, 30, 40), split_operands=True) == (64, 64, 1, 4, 16)
    assert conv3d_blocking(160, 160, (1, 7, 7), (1, 30, 40), split_operands=True) == (32, 32, 1, 4, 16)


def test_trilinear_by_matrices_matches_interpolate():
    x = torch.randn(1, 3, 4, 5, 2, dtype=torch.float64)
    ref = F.interpolate(x.permute(0, 4, 1, 2, 3), scale_factor=4, mode="trilinear", align_corners=False)
    torch.testing.assert_close(dec.trilinear_by_matrices(x), ref.permute(0, 2, 3, 4, 1), rtol=1e-12, atol=1e-12)


def test_tent_lookup_equals_grid_sample():
    g = torch.Generator().manual_seed(1)
    vals = torch.randn(6, 3, 10, generator=g)
    x = torch.rand(6, 9, generator=g) * 14 - 2
    grid = torch.stack([2 * x / 9 - 1, torch.zeros_like(x)], dim=-1).reshape(6, 1, 9, 2)
    ref = F.grid_sample(vals.reshape(6, 3, 1, 10), grid, align_corners=True)[:, :, 0]
    torch.testing.assert_close(TorchOps._tent(vals, x), ref, rtol=1e-5, atol=1e-5)
