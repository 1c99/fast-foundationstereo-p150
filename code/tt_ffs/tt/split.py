"""Split-precision operands for the front of the network (profile field `front="split"`).

The FPU cuts an fp32 operand to about TF32 and bf16 keeps 8 significant bits. Here every linear op runs on the two
bf16 halves of its fp32 operands, hi = bf16(x) and lo = bf16(x - hi), and sums hi*hi + hi*lo + lo*hi in fp32 DEST at
HiFi4 (lo*lo is dropped). A matmul does it in one call by repeating the K axis; conv3d has the same scheme built in
(Conv3dConfig.enable_fp32_operand_split), and 2D convs run through it with a depth of one.
"""

from __future__ import annotations

import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG


def split_device(t):
    """(hi, lo) bf16 tiles of an fp32 tile tensor; the residual is taken in fp32 on the SFPU."""
    hi = ttnn.typecast(t, ttnn.bfloat16)
    lo = ttnn.typecast(ttnn.subtract(t, ttnn.typecast(hi, ttnn.float32), memory_config=DRAM), ttnn.bfloat16)
    return hi, lo


def _pad_to_tile(t, axis: int):
    n = t.shape[axis]
    if n % 32 == 0:
        return t
    pads = [(0, 0)] * len(t.shape)
    pads[axis] = (0, 32 - n % 32)
    return ttnn.pad(t, pads, 0.0)


def matmul(a, b, kcfg, transpose_b: bool = False):
    """a @ b (a @ b^T) of two fp32 tile tensors, fp32 result."""
    ah, al = (_pad_to_tile(t, -1) for t in split_device(a))
    bh, bl = split_device(b)
    if transpose_b:
        bh, bl = (ttnn.transpose(t, -2, -1) for t in (bh, bl))
    bh, bl = _pad_to_tile(bh, -2), _pad_to_tile(bl, -2)
    x = ttnn.concat([ah, ah, al], dim=-1, memory_config=DRAM)
    y = ttnn.concat([bh, bl, bh], dim=-2, memory_config=DRAM)
    return ttnn.matmul(x, y, compute_kernel_config=kcfg, dtype=ttnn.float32, memory_config=DRAM)


def matmul_const(a, c, kcfg):
    """a @ c of an fp32 tile tensor and a constant whose entries are exact in bf16 (only `a` needs the split)."""
    ah, al = (_pad_to_tile(t, -1) for t in split_device(a))
    c = c if c.dtype == ttnn.bfloat16 else ttnn.typecast(c, ttnn.bfloat16)
    c = _pad_to_tile(c, -2)
    x = ttnn.concat([ah, al], dim=-1, memory_config=DRAM)
    y = ttnn.concat([c, c], dim=-2, memory_config=DRAM)
    return ttnn.matmul(x, y, compute_kernel_config=kcfg, dtype=ttnn.float32, memory_config=DRAM)


def linear_input(t):
    hi, lo = (_pad_to_tile(v, -1) for v in split_device(t))
    return ttnn.concat([hi, hi, lo], dim=-1, memory_config=DRAM)
