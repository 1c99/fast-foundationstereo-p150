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
