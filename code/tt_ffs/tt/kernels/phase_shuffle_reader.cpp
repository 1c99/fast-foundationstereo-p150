// SPDX-License-Identifier: Apache-2.0
// Pixel shuffle of the stride-2 deconv3d, reader (NCRISC). The 8 phase tensors hold one page per voxel (d, h, w) of the
// input grid; output voxel (o_d, o_h, o_w) of the doubled grid is voxel (o_d / 2, o_h / 2, o_w / 2) of phase
// 4 (o_d % 2) + 2 (o_h % 2) + (o_w % 2). The output is produced in the units of rm_eltwise_writer.cpp: 32 pages
// (row0 + k) * NB + bank, back to back in one DRAM bank. One NoC read of a page per output voxel, no L1 copy.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t PAGE = get_compile_time_arg_val(1);
constexpr uint32_t NB = get_compile_time_arg_val(2);
constexpr uint32_t N = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr uint32_t H = get_compile_time_arg_val(5);
constexpr uint32_t W = get_compile_time_arg_val(6);
constexpr auto p_args = TensorAccessorArgs<7>();

constexpr uint32_t UNIT_BYTES = 32 * PAGE, TILES = UNIT_BYTES / 2048;
constexpr uint32_t OH = 2 * H, OW = 2 * W;
static_assert(NB == NUM_DRAM_BANKS, "host and device disagree on the DRAM bank count");

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    uint32_t addr[8];
    for (uint32_t i = 0; i < 8; ++i) {
        addr[i] = get_arg_val<uint32_t>(2 + i);
    }
    for (uint32_t u = u0; u < u0 + nu; u += K) {
        const uint32_t n = u0 + nu - u < K ? u0 + nu - u : K;
        cb_reserve_back(cb_out, n * TILES);
        uint32_t base = get_write_ptr(cb_out);
        for (uint32_t j = 0; j < n; ++j, base += UNIT_BYTES) {
            const uint32_t v = u + j;
            const uint32_t bank = v % NB;
            const uint32_t row0 = (v / NB) * 32;
            const uint32_t rows = bank < N ? (N - bank + NB - 1) / NB : 0;
            if (rows <= row0) {
                continue;
            }
            const uint32_t len = rows - row0 < 32 ? rows - row0 : 32;
            const uint32_t page0 = row0 * NB + bank;
            uint32_t oh = page0 / OW;
            uint32_t ow = page0 - oh * OW;
            uint32_t od = oh / OH;
            oh -= od * OH;
            uint32_t dst = base;
            for (uint32_t k = 0; k < len; ++k, dst += PAGE) {
                const uint32_t phase = ((od & 1) << 2) | ((oh & 1) << 1) | (ow & 1);
                const uint32_t page = ((od >> 1) * H + (oh >> 1)) * W + (ow >> 1);
                noc_async_read(TensorAccessor(p_args, addr[phase], PAGE).get_noc_addr(page), dst, PAGE);
                ow += NB;
                while (ow >= OW) {
                    ow -= OW;
                    if (++oh == OH) {
                        oh = 0;
                        ++od;
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_out, n * TILES);
    }
}
