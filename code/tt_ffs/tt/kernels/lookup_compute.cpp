// SPDX-License-Identifier: Apache-2.0
// Fused geo-lookup, compute (TRISC). Per block: tilize the staging rows (volume [32 x 320] -> 10 tiles per level,
// correlation [32 x 64] -> 2 tiles per level), then per output tile out = T_lo + f * (T_lo+1 - T_lo) on the SFPU in
// fp32 DEST, with f broadcast from column 0 of the reader's fp32 frac tile, packed to bf16. MODE 0 (stage): the
// writer drains the staging CBs, nothing runs here.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

constexpr uint32_t cb_geo = get_compile_time_arg_val(0);
constexpr uint32_t cb_corr = get_compile_time_arg_val(1);
constexpr uint32_t cb_frac = get_compile_time_arg_val(2);
constexpr uint32_t cb_tiles = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr uint32_t MODE = get_compile_time_arg_val(5);

constexpr uint32_t GEO_PAGES = 20, CORR_PAGES = 4, FRAC_TILES = 4, TILES = 24;
constexpr uint32_t D_LO = 0, D_HI = 1, D_F = 2;

FORCE_INLINE void load(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, idx, dst);
}

FORCE_INLINE void lerp_tile(uint32_t lo, uint32_t frac_idx) {
    cb_reserve_back(cb_out, 1);
    tile_regs_acquire();
    load(cb_frac, frac_idx, D_F);
    load(cb_tiles, lo + 1, D_HI);
    copy_tile(cb_tiles, lo, D_LO);
    sub_binary_tile_init();
    sub_binary_tile(D_HI, D_LO, D_HI);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(D_HI, D_F);
    add_binary_tile_init();
    add_binary_tile(D_HI, D_LO, D_HI);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(D_HI, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
}

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    if constexpr (MODE == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_geo, cb_tiles);
    for (uint32_t b = 0; b < nblocks; ++b) {
        cb_wait_front(cb_geo, GEO_PAGES);
        cb_reserve_back(cb_tiles, TILES);
        reconfig_data_format_srca(cb_geo);
        pack_reconfig_data_format(cb_tiles);
        tilize_init(cb_geo, 10, cb_tiles);
        tilize_block(cb_geo, 10, cb_tiles, 0, 0);
        tilize_block(cb_geo, 10, cb_tiles, 10, 12);
        tilize_uninit(cb_geo, cb_tiles);
        cb_pop_front(cb_geo, GEO_PAGES);
        cb_wait_front(cb_corr, CORR_PAGES);
        tilize_init(cb_corr, 2, cb_tiles);
        tilize_block(cb_corr, 2, cb_tiles, 0, 10);
        tilize_block(cb_corr, 2, cb_tiles, 2, 22);
        tilize_uninit(cb_corr, cb_tiles);
        cb_pop_front(cb_corr, CORR_PAGES);
        cb_push_back(cb_tiles, TILES);

        cb_wait_front(cb_tiles, TILES);
        cb_wait_front(cb_frac, FRAC_TILES);
        pack_reconfig_data_format(cb_out);
        for (uint32_t l = 0; l < 2; ++l) {
            for (uint32_t k = 0; k < 9; ++k) {
                lerp_tile(12 * l + k, 2 * l);
            }
            lerp_tile(12 * l + 10, 2 * l + 1);
        }
        cb_pop_front(cb_tiles, TILES);
        cb_pop_front(cb_frac, FRAC_TILES);
    }
}
