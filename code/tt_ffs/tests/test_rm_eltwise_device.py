"""The row-major eltwise kernel (tt/rm_eltwise.py) against the ttnn TILE ops it replaces, bit for bit, on random bf16
volumes of the cost filter's four resolutions."""
import pytest
import torch

pytestmark = pytest.mark.device

# [D, H, W, C] of the hourglass levels; 15 x 20 = 300 pixels is not a multiple of the bank count, 40 x 30 not of 256.
SHAPES = [(48, 120, 160, 32), (24, 60, 80, 64), (12, 30, 40, 128), (6, 15, 20, 192)]
MODES = ["relu", "leaky", "gate", "add", "add_relu"]


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        yield dev


def volume(shape, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g) * 4
    flat = x.view(-1)
    flat[::97] = 0.0
    flat[1::89] = -0.0
    flat[2::83] *= 1e-30
    return x.bfloat16()


def ttnn_reference(dev, mode, x, y, g):
    import ttnn
    D, H, W, C = x.shape
    dram = ttnn.DRAM_MEMORY_CONFIG
    tile = lambda t: ttnn.from_torch(t.reshape(1, 1, -1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                     device=dev, memory_config=dram)
    xt = tile(x)
    if mode == "relu":
        r = ttnn.relu(xt)
    elif mode == "leaky":
        r = ttnn.leaky_relu(xt, negative_slope=0.01)
    elif mode == "gate":
        r = ttnn.multiply(ttnn.reshape(xt, (1, D, H * W, C)), tile(g), memory_config=dram)
    elif mode == "add":
        r = ttnn.add(xt, tile(y), memory_config=dram)
    else:
        r = ttnn.relu(ttnn.add(xt, tile(y), memory_config=dram))
    return ttnn.to_torch(r).reshape(x.shape)


def kernel(dev, mode, x, y, g):
    import ttnn
    from tt_ffs.tt.rm_eltwise import rm_eltwise
    rm = lambda t: ttnn.from_torch(t.unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,  # noqa: E731
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b = {"gate": lambda: rm(g.reshape(1, -1, x.shape[-1])), "add": lambda: rm(y), "add_relu": lambda: rm(y)}
    out = rm_eltwise(rm(x), mode, b[mode]() if mode in b else None)
    return ttnn.to_torch(out).reshape(x.shape)


def same_bits(a, b):
    return torch.equal(a.bfloat16().view(torch.int16), b.bfloat16().view(torch.int16))


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"C{s[-1]}")
@pytest.mark.parametrize("mode", MODES)
def test_bit_identical_to_ttnn_tile_op(device, mode, shape):
    x, y = volume(shape, 1), volume(shape, 2)
    g = torch.rand(shape[1:], generator=torch.Generator().manual_seed(3)).bfloat16()
    ref = ttnn_reference(device, mode, x, y, g)
    got = kernel(device, mode, x, y, g)
    assert same_bits(got, ref), f"{mode} {shape}: {float((got.float() != ref.float()).float().mean()):.3g} differ"


@pytest.mark.parametrize("shape", [SHAPES[0], SHAPES[3]], ids=lambda s: f"C{s[-1]}")
def test_comparison_catches_a_misplaced_gate(device, shape):
    x = volume(shape, 1)
    g = torch.rand(shape[1:], generator=torch.Generator().manual_seed(3)).bfloat16()
    ref = ttnn_reference(device, "gate", x, None, g)
    got = kernel(device, "gate", x, None, torch.roll(g, 1, dims=1))
    assert not same_bits(got, ref)
