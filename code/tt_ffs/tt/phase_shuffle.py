"""The pixel shuffle of the stride-2 deconv3d, and the activation after it, as one ttnn.generic_op.

ttnn does it as concat + reshape + 6-D permute + reshape + leaky_relu, each a pass over the whole volume. Here the
reader (kernels/phase_shuffle_reader.cpp) fetches every output voxel from the phase tensor it lives in and lays it into
the bank-contiguous units of tt/rm_eltwise.py, whose compute and writer kernels finish the job."""
import os
import struct

import ttnn

from .lookup_kernel import _core_ranges, split
from .rm_eltwise import _KDIR, BLOCK_TILES, CB_A, CB_B, CB_OUT, LEAKY_SLOPE, MODES


def phase_shuffle(phases, act=None, ncores=None):
    """phases: the 8 conv3d outputs [B, D, H, W, C] in the order of product((0, 1), repeat=3) over the parities
    (d, h, w); ROW_MAJOR bf16 DRAM-interleaved, C a multiple of 32. Returns [B, 2D, 2H, 2W, C] row-major with
    act (None, "relu", "leaky") applied."""
    m = MODES["copy" if act is None else act]
    assert act in (None, "relu", "leaky"), act
    assert len(phases) == 8
    B, D, H, W, C = phases[0].shape
    for t in phases:
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.ROW_MAJOR_LAYOUT, (t.dtype, t.layout)
        assert tuple(t.shape) == (B, D, H, W, C) and not t.is_sharded(), t.shape
        assert t.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert C % 32 == 0, C
    device = phases[0].device()
    NB = device.dram_grid_size().x * device.dram_grid_size().y
    N, page, tiles = 8 * B * D * H * W, 2 * C, C // 32
    units = NB * -(-(-(-N // NB)) // 32)
    K = max(1, BLOCK_TILES // tiles)
    grid = device.compute_with_storage_grid_size()
    ncores = min(ncores or grid.x * grid.y, units)
    crs = _core_ranges(grid, ncores)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 2 * D, 2 * H, 2 * W, C]), ttnn.bfloat16,
                                         ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    addrs = [t.buffer_address() for t in phases]
    r_rt, c_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (u0, nu) in enumerate(split(units, ncores)):
        x, y = i % grid.x, i // grid.x
        r_rt[x][y] = [u0, nu] + addrs
        c_rt[x][y] = [nu]
        w_rt[x][y] = [out.buffer_address(), u0, nu]

    def cb(idx):
        return ttnn.CBDescriptor(total_size=2 * K * tiles * 2048, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, name), core_ranges=crs, compile_time_args=ct,
                                     source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, runtime_args=rt,
                                     config=config)

    sizes = [page, NB, N, K]
    slope = struct.unpack("<I", struct.pack("<f", LEAKY_SLOPE))[0]
    kernels = [
        kernel("phase_shuffle_reader.cpp",
               [CB_A] + sizes + [H, W] + ttnn.TensorAccessorArgs(phases[0]).get_compile_time_args(), r_rt,
               ttnn.ReaderConfigDescriptor()),
        kernel("rm_eltwise_writer.cpp",
               [CB_A if act is None else CB_OUT] + sizes + ttnn.TensorAccessorArgs(out).get_compile_time_args(), w_rt,
               ttnn.WriterConfigDescriptor()),
        kernel("rm_eltwise_compute.cpp", [CB_A, CB_B, CB_OUT, m, tiles, K, slope], c_rt,
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                            math_approx_mode=False)),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(CB_A)] + ([] if act is None else [cb(CB_OUT)]))
    ttnn.generic_op(list(phases) + [out], prog)
    return out
