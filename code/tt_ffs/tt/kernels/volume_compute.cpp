// SPDX-License-Identifier: Apache-2.0
// Fused cost volume, compute (TRISC). Per disparity: tilize the shifted right rows into RT = KT + 1 fp32 tiles
// (r, then pr), multiply l * r tile by tile on the SFPU in fp32 DEST (the LLK of ttnn.multiply on fp32), copy the pr
// tile through, then one matmul accumulation in fp32 DEST: the RT product tiles with Gx (group sums, pr to its
// columns) plus the block's pl tile with Gx's last tile (pl to its columns), packed bf16 as today's
// ttnn.matmul(prod, G) does.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

constexpr uint32_t cb_lt = get_compile_time_arg_val(0);
constexpr uint32_t cb_pl = get_compile_time_arg_val(1);
constexpr uint32_t cb_rrm = get_compile_time_arg_val(2);
constexpr uint32_t cb_rt = get_compile_time_arg_val(3);
constexpr uint32_t cb_prod = get_compile_time_arg_val(4);
constexpr uint32_t cb_gx = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t D = get_compile_time_arg_val(7);
constexpr uint32_t KT = get_compile_time_arg_val(8);

constexpr uint32_t RT = KT + 1;

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_rrm, cb_rt);
    cb_wait_front(cb_gx, RT + 1);
    for (uint32_t b = 0; b < nblocks; ++b) {
        cb_wait_front(cb_lt, KT);
        cb_wait_front(cb_pl, 1);
        for (uint32_t d = 0; d < D; ++d) {
            cb_wait_front(cb_rrm, RT);
            cb_reserve_back(cb_rt, RT);
            reconfig_data_format_srca(cb_rrm);
            pack_reconfig_data_format(cb_rt);
            tilize_init(cb_rrm, RT, cb_rt);
            tilize_block(cb_rrm, RT, cb_rt);
            tilize_uninit(cb_rrm, cb_rt);
            cb_push_back(cb_rt, RT);
            cb_pop_front(cb_rrm, RT);

            cb_wait_front(cb_rt, RT);
            cb_reserve_back(cb_prod, RT);
            pack_reconfig_data_format(cb_prod);
            // Two tiles per DEST acquire (fp32 DEST holds four): l_j to slot 2i, r_j to slot 2i + 1.
            for (uint32_t k = 0; k < RT; k += 2) {
                const uint32_t n = k + 1 < RT ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_lt);
                copy_init(cb_lt);
                for (uint32_t i = 0; i < n; ++i) {
                    if (k + i < KT) {
                        copy_tile(cb_lt, k + i, 2 * i);
                    }
                }
                copy_init(cb_rt);
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(cb_rt, k + i, 2 * i + 1);
                }
                mul_binary_tile_init();
                for (uint32_t i = 0; i < n; ++i) {
                    if (k + i < KT) {
                        mul_binary_tile(2 * i, 2 * i + 1, 2 * i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(k + i < KT ? 2 * i : 2 * i + 1, cb_prod);
                }
                tile_regs_release();
            }
            cb_push_back(cb_prod, RT);
            cb_pop_front(cb_rt, RT);

            cb_wait_front(cb_prod, RT);
            cb_reserve_back(cb_out, 1);
            reconfig_data_format(cb_gx, cb_prod);
            pack_reconfig_data_format(cb_out);
            matmul_init(cb_prod, cb_gx);
            tile_regs_acquire();
            for (uint32_t k = 0; k < RT; ++k) {
                matmul_tiles(cb_prod, cb_gx, k, k, 0);
            }
            matmul_tiles(cb_pl, cb_gx, 0, RT, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            cb_pop_front(cb_prod, RT);
        }
        cb_pop_front(cb_lt, KT);
        cb_pop_front(cb_pl, 1);
    }
}
