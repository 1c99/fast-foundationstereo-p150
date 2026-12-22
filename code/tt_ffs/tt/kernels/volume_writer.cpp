// SPDX-License-Identifier: Apache-2.0
// Fused cost volume, writer (BRISC). The output of block b at disparity d is tile id d * NB + b of the
// [D * N, 32] bf16 TILE volume (row d * N + n, n = b * 32 + p).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t D = get_compile_time_arg_val(1);
constexpr uint32_t NB = get_compile_time_arg_val(2);
constexpr auto o_args = TensorAccessorArgs<3>();

constexpr uint32_t TILE = 2048;

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t block0 = get_arg_val<uint32_t>(1);
    const uint32_t nblocks = get_arg_val<uint32_t>(2);
    const auto oa = TensorAccessor(o_args, o_addr, TILE);
    for (uint32_t blk = block0; blk < block0 + nblocks; ++blk) {
        for (uint32_t d = 0; d < D; ++d) {
            cb_wait_front(cb_out, 1);
            noc_async_write(get_read_ptr(cb_out), oa.get_noc_addr(d * NB + blk), TILE);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
