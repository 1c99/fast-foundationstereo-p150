"""The deconv3d pixel-shuffle kernel (tt/phase_shuffle.py) against torch and the ttnn op chain it replaces, bit for
bit, on random bf16 phases of the cost filter's three deconvs."""
import pytest
import torch

pytestmark = pytest.mark.device

# [B, D, H, W, C] of one phase; the last two have page counts that are no multiple of the 8 DRAM banks or of 256.
SHAPES = [(1, 24, 60, 80, 32), (1, 12, 30, 40, 64), (1, 6, 15, 20, 128), (2, 3, 5, 7, 32)]


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        yield dev


def phases(shape):
    g = torch.Generator().manual_seed(5)
    return [(torch.randn(shape, generator=g) * 4).bfloat16() for _ in range(8)]


def torch_shuffle(ys):
    B, D, H, W, C = ys[0].shape
    y = torch.stack(ys, dim=4).reshape(B, D, H, W, 2, 2, 2, C)
    return y.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, 2 * D, 2 * H, 2 * W, C)


def ttnn_chain(ts, act):
    import ttnn
    B, D, H, W, C = ts[0].shape
    y = ttnn.reshape(ttnn.concat(ts, dim=4), (B * D, H, W, 2, 2, 2 * C))
    y = ttnn.reshape(ttnn.permute(y, (0, 3, 1, 4, 2, 5)), (1, 1, 8 * B * D * H * W, C))
    y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
    y = {None: lambda t: t, "leaky": lambda t: ttnn.leaky_relu(t, negative_slope=0.01)}[act](y)
    return ttnn.to_torch(y).reshape(B, 2 * D, 2 * H, 2 * W, C)


def same_bits(a, b):
    return torch.equal(a.bfloat16().view(torch.int16), b.bfloat16().view(torch.int16))


@pytest.mark.parametrize("act", [None, "leaky"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_bit_identical_to_the_ttnn_chain(device, shape, act):
    import ttnn
    from tt_ffs.tt.phase_shuffle import phase_shuffle
    ys = phases(shape)
    ts = [ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG) for y in ys]
    got = ttnn.to_torch(phase_shuffle(ts, act))
    assert tuple(got.shape) == tuple(torch_shuffle(ys).shape)
    assert same_bits(got, ttnn_chain(ts, act))
    if act is None:
        assert same_bits(got, torch_shuffle(ys))
        swapped = torch_shuffle([ys[i ^ 1] for i in range(8)])
        assert not same_bits(got, swapped)
