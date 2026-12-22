"""The cost volume (group-wise correlation + concatenation) as one ttnn.generic_op.

Kernels: kernels/volume_reader.cpp (per 32-pixel block the l and pl tiles and the right window of the image row,
zero left of the image, one L1 copy per disparity), kernels/volume_compute.cpp (tilize, the fp32 SFPU product and
the matmul with Gx), kernels/volume_writer.cpp (tile writes). The math is reference/volume_oracle.py. Work split:
blocks of 32 pixels, contiguous runs of blocks per core over the whole worker grid, all disparities of a block on one
core.
"""
import os

import ttnn

from .lookup_kernel import _alloc, _core_ranges, split

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CB_LT, CB_PL, CB_RRM, CB_WIN, CB_GX, CB_RT, CB_PROD, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 16


def fused_cost_volume(l, pl, r, pr, gx, W, D, nblocks=None, ncores=None):
    """l [1, 1, N, C] and pl [1, 1, N, P] fp32 TILE; r [1, 1, N, C] and pr [1, 1, N, P] fp32 row-major (one page per
    pixel); gx [C + 64, 32] fp32 TILE (reference/volume_oracle.gx_matrix); W the image width, D disparities. Returns
    the [1, 1, D * N, 32] bf16 TILE volume, row d * N + n. nblocks and ncores restrict the run to the first blocks
    and cores (tests)."""
    N, C, P = l.shape[2], l.shape[3], pl.shape[3]
    KT = C // 32
    assert N % W == 0 and W % 32 == 0 and C % 32 == 0 and P <= 16, (N, W, C, P)
    assert tuple(r.shape) == tuple(l.shape) and tuple(pr.shape) == tuple(pl.shape)
    assert all(t.dtype == ttnn.float32 for t in (l, pl, r, pr, gx))
    assert l.layout == pl.layout == gx.layout == ttnn.TILE_LAYOUT
    assert r.layout == pr.layout == ttnn.ROW_MAJOR_LAYOUT and tuple(gx.shape)[-2:] == (C + 64, 32)
    device = l.device()
    grid = device.compute_with_storage_grid_size()
    NB = N // 32
    nblocks = nblocks or NB
    ncores = min(ncores or grid.x * grid.y, nblocks)
    crs = _core_ranges(grid, ncores)
    out = _alloc(device, D * N, 32, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def cb(idx, dtype, page, n):
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)])

    f32, T, RT = ttnn.float32, 4096, KT + 1
    cbs = [cb(CB_LT, f32, T, KT), cb(CB_PL, f32, T, 1), cb(CB_RRM, f32, T, 2 * RT),
           cb(CB_WIN, f32, (D - 1 + 32) * RT * 128, 1), cb(CB_GX, f32, T, RT + 1), cb(CB_RT, f32, T, RT),
           cb(CB_PROD, f32, T, RT), cb(CB_OUT, ttnn.bfloat16, 2048, 4)]
    r_rt, c_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (b0, nb) in enumerate(split(nblocks, ncores)):
        x, y = i % grid.x, i // grid.x
        r_rt[x][y] = [t.buffer_address() for t in (l, pl, r, pr, gx)] + [b0, nb]
        c_rt[x][y] = [nb]
        w_rt[x][y] = [out.buffer_address(), b0, nb]
    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader_ct = [CB_LT, CB_PL, CB_RRM, CB_WIN, CB_GX, W, D, KT, P]
    for t in (l, pl, r, pr, gx):
        reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    reader = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "volume_reader.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=reader_ct, runtime_args=r_rt,
                                   config=ttnn.ReaderConfigDescriptor())
    writer_ct = [CB_OUT, D, NB] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "volume_writer.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=writer_ct, runtime_args=w_rt,
                                   config=ttnn.WriterConfigDescriptor())
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for c in (CB_LT, CB_RRM, CB_RT):
        modes[c] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "volume_compute.cpp"), source_type=fp,
                                    core_ranges=crs, compile_time_args=[CB_LT, CB_PL, CB_RRM, CB_RT, CB_PROD, CB_GX,
                                                                        CB_OUT, D, KT],
                                    runtime_args=c_rt, config=cc)
    ttnn.generic_op([l, pl, r, pr, gx, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[],
                                                                    cbs=cbs))
    return out
