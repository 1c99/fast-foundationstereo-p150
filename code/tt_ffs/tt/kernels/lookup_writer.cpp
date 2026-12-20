// SPDX-License-Identifier: Apache-2.0
// Fused geo-lookup, writer (BRISC). MODE 1 (full): write the block's 20 output tiles to tile ids block * 20 + j of
// the [N, 640] bf16 TILE output. MODE 0 (stage, a test mode): write each pixel's four staging rows to its page of a
// [N, 768] bf16 row-major tensor and the block's four frac tiles to tile ids block * 4 + j of an [N, 128] fp32 TILE
// tensor.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_geo = get_compile_time_arg_val(0);
constexpr uint32_t cb_corr = get_compile_time_arg_val(1);
constexpr uint32_t cb_frac = get_compile_time_arg_val(2);
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t MODE = get_compile_time_arg_val(4);
constexpr auto o_args = TensorAccessorArgs<5>();
constexpr auto f_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

constexpr uint32_t OUT_TILES = 20, TILE_BYTES = 2048, FRAC_BYTES = 4096, FRAC_TILES = 4;
constexpr uint32_t GEO_PAGES = 20, CORR_PAGES = 4, GW = 640, CWB = 128, GEO_LVL = 32 * GW, CORR_LVL = 32 * CWB;
constexpr uint32_t STAGE_ROW = 2 * GW + 2 * CWB;

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t f_addr = get_arg_val<uint32_t>(1);
    const uint32_t block0 = get_arg_val<uint32_t>(2);
    const uint32_t nblocks = get_arg_val<uint32_t>(3);
    if constexpr (MODE == 1) {
        const auto oa = TensorAccessor(o_args, o_addr, TILE_BYTES);
        for (uint32_t blk = block0; blk < block0 + nblocks; ++blk) {
            for (uint32_t j = 0; j < OUT_TILES; ++j) {
                cb_wait_front(cb_out, 1);
                noc_async_write(get_read_ptr(cb_out), oa.get_noc_addr(blk * OUT_TILES + j), TILE_BYTES);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
    } else {
        const auto oa = TensorAccessor(o_args, o_addr, STAGE_ROW);
        const auto fa = TensorAccessor(f_args, f_addr, FRAC_BYTES);
        for (uint32_t blk = block0; blk < block0 + nblocks; ++blk) {
            cb_wait_front(cb_geo, GEO_PAGES);
            cb_wait_front(cb_corr, CORR_PAGES);
            cb_wait_front(cb_frac, FRAC_TILES);
            const uint32_t geo = get_read_ptr(cb_geo);
            const uint32_t corr = get_read_ptr(cb_corr);
            const uint32_t frac = get_read_ptr(cb_frac);
            for (uint32_t p = 0; p < 32; ++p) {
                const uint32_t n = blk * 32 + p;
                noc_async_write(geo + p * GW, oa.get_noc_addr(n, 0), GW);
                noc_async_write(geo + GEO_LVL + p * GW, oa.get_noc_addr(n, GW), GW);
                noc_async_write(corr + p * CWB, oa.get_noc_addr(n, 2 * GW), CWB);
                noc_async_write(corr + CORR_LVL + p * CWB, oa.get_noc_addr(n, 2 * GW + CWB), CWB);
            }
            for (uint32_t j = 0; j < FRAC_TILES; ++j) {
                noc_async_write(frac + j * FRAC_BYTES, fa.get_noc_addr(blk * FRAC_TILES + j), FRAC_BYTES);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_geo, GEO_PAGES);
            cb_pop_front(cb_corr, CORR_PAGES);
            cb_pop_front(cb_frac, FRAC_TILES);
        }
    }
    noc_async_write_barrier();
}
