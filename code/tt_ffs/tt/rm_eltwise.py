"""Elementwise ops on ROW_MAJOR bf16 DRAM tensors as one ttnn.generic_op, with no tilize or untilize.

The tensor is read in units of 32 pages that sit back to back in one DRAM bank (pages row * NB + bank for 32
consecutive rows), one NoC read per unit, so the cost is the bytes and not the stick count. Kernels:
kernels/rm_eltwise_reader.cpp, kernels/rm_eltwise_compute.cpp (the LLK calls of ttnn's bf16 relu, leaky_relu, add and
multiply, so the results are bit-identical to those ops on TILE tensors), kernels/rm_eltwise_writer.cpp.

Modes: "relu", "leaky" (slope 0.01), "gate" (a[d, p, c] * b[p, c], b one page per pixel p, broadcast over the pages
of a in blocks of b's page count), "add", "add_relu" (relu(a + b)), and "copy" (no compute, for timing the data path).
"""
import os
import struct

import ttnn

from .lookup_kernel import _core_ranges, split

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CB_A, CB_B, CB_OUT = 0, 1, 16
MODES = {"copy": 0, "relu": 1, "leaky": 2, "gate": 3, "add": 4, "add_relu": 5}
LEAKY_SLOPE = 0.01
BLOCK_TILES = 8


def _pages(t):
    return t.volume() // t.shape[-1]


def rm_eltwise(a, mode, b=None, ncores=None):
    """a: ROW_MAJOR bf16 DRAM-interleaved, last dim C a multiple of 32. b: same shape (add, add_relu) or
    [..., HW, C] with the page count of a a multiple of HW (gate). Returns a new tensor shaped like a."""
    m = MODES[mode]
    two = mode in ("gate", "add", "add_relu")
    C = a.shape[-1]
    for t in [a] + ([b] if two else []):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.ROW_MAJOR_LAYOUT and t.shape[-1] == C, (t.shape, t.layout)
        assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded()
    assert C % 32 == 0, C
    N = _pages(a)
    HW = _pages(b) if mode == "gate" else 1
    assert mode != "gate" or N % HW == 0, (N, HW)
    assert mode not in ("add", "add_relu") or _pages(b) == N, (a.shape, b.shape)
    device = a.device()
    NB = device.dram_grid_size().x * device.dram_grid_size().y
    page, tiles = 2 * C, C // 32
    rows = -(-N // NB)
    units = NB * -(-rows // 32)
    K = max(1, BLOCK_TILES // tiles)
    grid = device.compute_with_storage_grid_size()
    ncores = min(ncores or grid.x * grid.y, units)
    crs = _core_ranges(grid, ncores)
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    bt = b if two else a

    def cb(idx):
        return ttnn.CBDescriptor(total_size=2 * K * tiles * 2048, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])

    r_rt, c_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (u0, nu) in enumerate(split(units, ncores)):
        x, y = i % grid.x, i // grid.x
        r_rt[x][y] = [a.buffer_address(), bt.buffer_address(), u0, nu]
        c_rt[x][y] = [nu]
        w_rt[x][y] = [out.buffer_address(), u0, nu]
    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader_ct = ([CB_A, CB_B, m, page, NB, N, K, HW] + ttnn.TensorAccessorArgs(a).get_compile_time_args()
                 + ttnn.TensorAccessorArgs(bt).get_compile_time_args())
    reader = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "rm_eltwise_reader.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=reader_ct, runtime_args=r_rt,
                                   config=ttnn.ReaderConfigDescriptor())
    writer_ct = [CB_A if mode == "copy" else CB_OUT, page, NB, N, K] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "rm_eltwise_writer.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=writer_ct, runtime_args=w_rt,
                                   config=ttnn.WriterConfigDescriptor())
    # binary_ng sets UnpackToDestFp32 on its SFPU inputs (multiply) even with a 16-bit DEST; FPU add and unary
    # leave the default.
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                      math_approx_mode=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    if mode == "gate":
        modes[CB_A] = modes[CB_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    slope = struct.unpack("<I", struct.pack("<f", LEAKY_SLOPE))[0]
    compute = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "rm_eltwise_compute.cpp"), source_type=fp,
                                    core_ranges=crs, compile_time_args=[CB_A, CB_B, CB_OUT, m, tiles, K, slope],
                                    runtime_args=c_rt, config=cc)
    cbs = [cb(CB_A)] + ([cb(CB_B)] if two else []) + ([cb(CB_OUT)] if mode != "copy" else [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    ttnn.generic_op([a] + ([b] if two else []) + [out], prog)
    return out
