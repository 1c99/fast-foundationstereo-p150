"""The refinement loop's geometry and correlation lookup as one ttnn.generic_op.

Kernels: kernels/lookup_reader.cpp (per pixel, the data-dependent window reads and the interpolation fractions),
kernels/lookup_compute.cpp (tilize, then the lerp on the SFPU in fp32 DEST), kernels/lookup_writer.cpp (tile writes).
The math is reference/lookup_windows.py. Work split: blocks of 32 pixels, contiguous runs of blocks per core over the
whole worker grid.
"""
import os

import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CB_DISP, CB_GEO, CB_CORR, CB_FRAC, CB_TILES, CB_OUT = 0, 1, 2, 3, 4, 16
MODES = {"stage": 0, "full": 1}
OUT_COLS, STAGE_COLS, FRAC_COLS = 640, 768, 128


def split(nblocks, ncores):
    """[(first block, block count)] per core, the counts differing by at most one."""
    base, rem = divmod(nblocks, ncores)
    out, b0 = [], 0
    for i in range(ncores):
        n = base + (i < rem)
        out.append((b0, n))
        b0 += n
    return out


def _core_ranges(grid, n):
    full_rows, rem = divmod(n, grid.x)
    rects = []
    if full_rows:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full_rows - 1)))
    if rem:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(rects)


def _alloc(device, N, cols, dtype, layout):
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, N, cols]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)


def fused_geo_lookup(disp, sources, W, mode="full", nblocks=None, ncores=None):
    """disp [1, 1, N, 1] fp32 TILE; sources [vol0, vol1, corr0, corr1], each [1, 1, N, P * 32] bf16 row-major (one
    page per pixel); W the level-0 image width (pixel n sits in column n % W). Returns the [1, 1, N, 640] bf16 TILE
    lookup, or in mode "stage" the staging rows [1, 1, N, 768] bf16 row-major and the frac tiles [1, 1, N, 128] fp32
    TILE. nblocks and ncores restrict the run to the first blocks and cores (tests)."""
    N = disp.shape[2]
    assert N % 32 == 0 and disp.dtype == ttnn.float32 and disp.layout == ttnn.TILE_LAYOUT, (N, disp.dtype)
    assert all(s.dtype == ttnn.bfloat16 and s.layout == ttnn.ROW_MAJOR_LAYOUT for s in sources)
    L0, L1, CW0, CW1 = (s.shape[-1] // 32 for s in sources)
    device = disp.device()
    grid = device.compute_with_storage_grid_size()
    nblocks = nblocks or N // 32
    ncores = min(ncores or grid.x * grid.y, nblocks)
    crs = _core_ranges(grid, ncores)

    if mode == "stage":
        out = _alloc(device, N, STAGE_COLS, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        frac = _alloc(device, N, FRAC_COLS, ttnn.float32, ttnn.TILE_LAYOUT)
    else:
        out = frac = _alloc(device, N, OUT_COLS, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def cb(idx, dtype, page, n):
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)])

    cbs = [cb(CB_DISP, ttnn.float32, 4096, 1), cb(CB_GEO, ttnn.bfloat16, 2048, 40),
           cb(CB_CORR, ttnn.bfloat16, 2048, 8), cb(CB_FRAC, ttnn.float32, 4096, 8),
           cb(CB_TILES, ttnn.bfloat16, 2048, 24), cb(CB_OUT, ttnn.bfloat16, 2048, 40)]
    r_rt, c_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (b0, nb) in enumerate(split(nblocks, ncores)):
        x, y = i % grid.x, i // grid.x
        r_rt[x][y] = [disp.buffer_address()] + [s.buffer_address() for s in sources] + [b0, nb]
        c_rt[x][y] = [nb]
        w_rt[x][y] = [out.buffer_address(), frac.buffer_address(), b0, nb]
    m = MODES[mode]
    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader_ct = [CB_DISP, CB_GEO, CB_CORR, CB_FRAC, W, L0, L1, CW0, CW1]
    for t in [disp] + list(sources):
        reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    reader = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "lookup_reader.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=reader_ct, runtime_args=r_rt,
                                   config=ttnn.ReaderConfigDescriptor())
    writer_ct = ([CB_GEO, CB_CORR, CB_FRAC, CB_OUT, m] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
                 + ttnn.TensorAccessorArgs(frac).get_compile_time_args())
    writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "lookup_writer.cpp"), source_type=fp,
                                   core_ranges=crs, compile_time_args=writer_ct, runtime_args=w_rt,
                                   config=ttnn.WriterConfigDescriptor())
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_FRAC] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "lookup_compute.cpp"), source_type=fp,
                                    core_ranges=crs, compile_time_args=[CB_GEO, CB_CORR, CB_FRAC, CB_TILES, CB_OUT, m],
                                    runtime_args=c_rt, config=cc)
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    outs = [out, frac] if mode == "stage" else [out]
    ttnn.generic_op([disp] + list(sources) + outs, prog)
    return (out, frac) if mode == "stage" else out
