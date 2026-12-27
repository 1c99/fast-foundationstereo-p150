"""conv3d blocking: (C_in_block, C_out_block, T_out_block, H_out_block, W_out_block) for one layer.

Constraints of ttnn.experimental.conv3d at 18b718f8 (conv3d device code): C_in_block divides the padded C_in and is a
multiple of 32; C_out_block is a multiple of 32 dividing the padded C_out with a tile count in {1, 2, 4}; one weight
block (kernel volume * C_in_block / 32 by C_out_block / 32 tiles) must fit in L1, capped at 216 tiles.
"""

ALIGN = 32
MAX_WEIGHT_TILES = 216
# The fp32 operand split (tt/split.py) holds fp32 activations and two weight tensors in L1: smaller blocks (p150 sweep
# 2026-12-24 over the front's layer shapes: these fit; 81-tap depthwise and 64-tap patch kernels do not fit at any).
SPLIT_MAX_WEIGHT_TILES = MAX_WEIGHT_TILES // 4
SPLIT_MAX_KERNEL = 49            # taps; larger kernels are decomposed in tt/ops.py
SPLIT_TARGET_VOXELS = 128
TARGET_VOXELS = 256   # p150 sweep (code/scripts/conv3d_sweep.py): 4x4x16 blocks beat 1x4x16 by 1.6x at 48x120x160
FULL_RES_VOXELS = 1 << 19        # 48x120x160 and up: 8x8x16 blocks were the fastest of the 2026-12-22 sweep
FULL_RES_TARGET_VOXELS = 1024


def _divisors_aligned(c: int):
    return [d for d in range(ALIGN, c + 1, ALIGN) if c % d == 0]


def c_in_block(cin: int, kernel_volume: int, n_t: int, max_weight_tiles: int = MAX_WEIGHT_TILES) -> int:
    fits = [d for d in _divisors_aligned(cin) if (kernel_volume * d // ALIGN) * n_t <= max_weight_tiles]
    return max(fits) if fits else ALIGN


def c_out_block(cout: int, kernel_volume: int = 1, dst_tiles: int = 4, max_weight_tiles: int = MAX_WEIGHT_TILES) -> int:
    n_t = -(-cout // ALIGN)
    fits = [d for d in (4, 2, 1) if d <= dst_tiles and n_t % d == 0 and kernel_volume * d <= max_weight_tiles]
    if not fits and kernel_volume <= MAX_WEIGHT_TILES:
        fits = [1]                                   # one input tile and one output tile always go together
    if not fits:
        raise ValueError(f"a {kernel_volume}-tap conv3d kernel does not fit one L1 weight block")
    return fits[0] * ALIGN


def spatial_block(out_dhw, stride=(1, 1, 1), split_operands: bool = False):
    """W up to 16 and H up to 4 output voxels per block; T takes the rest of the voxel target. Strided convs keep
    the 64-voxel blocks of the earlier ports (the sweep covered stride 1 only)."""
    d, h, w = out_dhw
    if split_operands:
        w_b, h_b = min(w, 16), min(h, 4)
        target = SPLIT_TARGET_VOXELS if tuple(stride) == (1, 1, 1) else 64
        return min(d, max(1, target // (w_b * h_b))), h_b, w_b
    full = tuple(stride) == (1, 1, 1) and d * h * w >= FULL_RES_VOXELS
    w_b = min(w, 16)
    h_b = min(h, 8 if full else 4)
    if full:
        target = FULL_RES_TARGET_VOXELS
    else:
        target = TARGET_VOXELS if tuple(stride) == (1, 1, 1) else 64
    t_b = min(d, max(1, target // (w_b * h_b)))
    return t_b, h_b, w_b


def conv3d_blocking(cin: int, cout: int, kernel, out_dhw, stride=(1, 1, 1), split_operands: bool = False):
    kv = kernel[0] * kernel[1] * kernel[2]
    limit = SPLIT_MAX_WEIGHT_TILES if split_operands else MAX_WEIGHT_TILES
    cout_b = c_out_block(cout, kv, max_weight_tiles=limit)
    return ((c_in_block(cin, kv, cout_b // ALIGN, limit), cout_b) + spatial_block(out_dhw, stride, split_operands))
