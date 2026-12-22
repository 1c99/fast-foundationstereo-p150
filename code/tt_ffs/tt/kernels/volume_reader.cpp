// SPDX-License-Identifier: Apache-2.0
// Fused cost volume, reader (NCRISC). Once: the Gx tiles. Per 32-pixel block (pixels x0 .. x0 + 31 of one image row):
// the block's KT fp32 tiles of l and its pl tile (faces 0 and 2 only, columns P.. zeroed, so tile padding never reaches
// the matmul), then the right window: sticks x0 - (D - 1) .. x0 + 31 of the same image row, each [r (C) | pr (P) | 0]
// fp32, zero left of the image. For each disparity d the 32 sticks from window index D - 1 - d (pixel x reads stick
// x - d) are copied L1 to L1 into the tilize input.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_lt = get_compile_time_arg_val(0);
constexpr uint32_t cb_pl = get_compile_time_arg_val(1);
constexpr uint32_t cb_rrm = get_compile_time_arg_val(2);
constexpr uint32_t cb_win = get_compile_time_arg_val(3);
constexpr uint32_t cb_gx = get_compile_time_arg_val(4);
constexpr uint32_t W = get_compile_time_arg_val(5);
constexpr uint32_t D = get_compile_time_arg_val(6);
constexpr uint32_t KT = get_compile_time_arg_val(7);
constexpr uint32_t P = get_compile_time_arg_val(8);
constexpr auto l_args = TensorAccessorArgs<9>();
constexpr auto pl_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<pl_args.next_compile_time_args_offset()>();
constexpr auto pr_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<pr_args.next_compile_time_args_offset()>();

constexpr uint32_t TILE = 4096, FACE = 1024, RBYTES = KT * 128, STICK = RBYTES + 128, NWIN = D - 1 + 32;
constexpr uint32_t RT = KT + 1, GT = KT + 2;

FORCE_INLINE void zero(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

void kernel_main() {
    const uint32_t l_addr = get_arg_val<uint32_t>(0);
    const uint32_t pl_addr = get_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_arg_val<uint32_t>(2);
    const uint32_t pr_addr = get_arg_val<uint32_t>(3);
    const uint32_t g_addr = get_arg_val<uint32_t>(4);
    const uint32_t block0 = get_arg_val<uint32_t>(5);
    const uint32_t nblocks = get_arg_val<uint32_t>(6);
    const auto la = TensorAccessor(l_args, l_addr, TILE);
    const auto pla = TensorAccessor(pl_args, pl_addr, TILE);
    const auto ra = TensorAccessor(r_args, r_addr, RBYTES);
    const auto pra = TensorAccessor(pr_args, pr_addr, P * 4);
    const auto ga = TensorAccessor(g_args, g_addr, TILE);

    cb_reserve_back(cb_gx, GT);
    for (uint32_t k = 0; k < GT; ++k) {
        noc_async_read(ga.get_noc_addr(k), get_write_ptr(cb_gx) + k * TILE, TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gx, GT);

    // cb_win is private scratch: reserved once, never pushed; the columns past pr stay zero.
    cb_reserve_back(cb_win, 1);
    const uint32_t win = get_write_ptr(cb_win);
    zero(win, NWIN * STICK);
    for (uint32_t blk = block0; blk < block0 + nblocks; ++blk) {
        const uint32_t n0 = blk * 32;
        const uint32_t x0 = n0 % W;
        cb_reserve_back(cb_lt, KT);
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read(la.get_noc_addr(blk * KT + k), get_write_ptr(cb_lt) + k * TILE, TILE);
        }
        cb_reserve_back(cb_pl, 1);
        const uint32_t pl = get_write_ptr(cb_pl);
        // cb_pl holds one tile, so its write pointer never moves: faces 1 and 3 are zeroed once.
        if (blk == block0) {
            zero(pl + FACE, FACE);
            zero(pl + 3 * FACE, FACE);
        }
        noc_async_read(pla.get_noc_addr(blk), pl, FACE);
        noc_async_read(pla.get_noc_addr(blk, 2 * FACE), pl + 2 * FACE, FACE);
        const uint32_t npad = x0 < D - 1 ? D - 1 - x0 : 0;
        for (uint32_t i = npad; i < NWIN; ++i) {
            const uint32_t n = n0 + i - (D - 1);
            noc_async_read(ra.get_noc_addr(n), win + i * STICK, RBYTES);
            noc_async_read(pra.get_noc_addr(n), win + i * STICK + RBYTES, P * 4);
        }
        for (uint32_t i = 0; i < npad; ++i) {
            zero(win + i * STICK, RBYTES + P * 4);
        }
        noc_async_read_barrier();
        for (uint32_t f = 0; f < 4; f += 2) {
            volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl + f * FACE);
            for (uint32_t i = 0; i < 16; ++i, row += 16) {
                for (uint32_t c = P; c < 16; ++c) {
                    row[c] = 0;
                }
            }
        }
        cb_push_back(cb_lt, KT);
        cb_push_back(cb_pl, 1);
        for (uint32_t d = 0; d < D; ++d) {
            cb_reserve_back(cb_rrm, RT);
            noc_async_read(get_noc_addr(win + (D - 1 - d) * STICK), get_write_ptr(cb_rrm), 32 * STICK);
            noc_async_read_barrier();
            cb_push_back(cb_rrm, RT);
        }
    }
}
