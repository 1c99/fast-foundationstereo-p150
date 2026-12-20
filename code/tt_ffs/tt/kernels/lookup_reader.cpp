// SPDX-License-Identifier: Apache-2.0
// Fused geo-lookup, reader (NCRISC). Per 32-pixel block: read the disp tile, then per pixel and level issue one
// NoC read for the volume window (10 sticks of 64 B from the pixel's page [L_l * 32] bf16) and one for the
// correlation window (2 sticks from [(W_l + 10) * 32] bf16), clamped to the page, out-of-range sticks zeroed in L1
// (grid_sample's zero padding). Each staging level is [32 rows x window] row-major, row p = pixel p, ready to
// tilize. The interpolation fractions go to column 0 of four fp32 tiles: f0, g0, f1, g1. One barrier per block.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_disp = get_compile_time_arg_val(0);
constexpr uint32_t cb_geo = get_compile_time_arg_val(1);
constexpr uint32_t cb_corr = get_compile_time_arg_val(2);
constexpr uint32_t cb_frac = get_compile_time_arg_val(3);
constexpr uint32_t W = get_compile_time_arg_val(4);
constexpr int32_t L0 = get_compile_time_arg_val(5);
constexpr int32_t L1 = get_compile_time_arg_val(6);
constexpr int32_t CW0 = get_compile_time_arg_val(7);
constexpr int32_t CW1 = get_compile_time_arg_val(8);
constexpr auto d_args = TensorAccessorArgs<9>();
constexpr auto g0_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
constexpr auto g1_args = TensorAccessorArgs<g0_args.next_compile_time_args_offset()>();
constexpr auto c0_args = TensorAccessorArgs<g1_args.next_compile_time_args_offset()>();
constexpr auto c1_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();

constexpr uint32_t STICK = 64, GWIN = 10, CWIN = 2, PAD = 5, RADIUS = 4;
constexpr uint32_t DISP_BYTES = 4096, FRAC_BYTES = 4096;
constexpr uint32_t GEO_LVL = 32 * GWIN * STICK, CORR_LVL = 32 * CWIN * STICK;
constexpr uint32_t GEO_PAGES = 2 * GEO_LVL / 2048, CORR_PAGES = 2 * CORR_LVL / 2048, FRAC_TILES = 4;

FORCE_INLINE int32_t ifloor(float x) {
    const int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? i - 1 : i;
}

FORCE_INLINE void zero(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

template <typename Acc>
FORCE_INLINE void window(const Acc& acc, uint32_t page, int32_t i0, int32_t n, int32_t len, uint32_t dst) {
    const int32_t a = i0 < 0 ? 0 : (i0 > len ? len : i0);
    const int32_t b = i0 + n > len ? len : (i0 + n < 0 ? 0 : i0 + n);
    if (b <= a) {
        zero(dst, n * STICK);
        return;
    }
    noc_async_read(acc.get_noc_addr(page, a * STICK), dst + (a - i0) * STICK, (b - a) * STICK);
    if (a > i0) {
        zero(dst, (a - i0) * STICK);
    }
    if (b < i0 + n) {
        zero(dst + (b - i0) * STICK, (i0 + n - b) * STICK);
    }
}

FORCE_INLINE void put_frac(uint32_t tile, uint32_t p, float v) {
    reinterpret_cast<volatile tt_l1_ptr float*>(tile)[(p >> 4) * 512 + (p & 15) * 16] = v;
}

void kernel_main() {
    const uint32_t d_addr = get_arg_val<uint32_t>(0);
    const uint32_t g0_addr = get_arg_val<uint32_t>(1);
    const uint32_t g1_addr = get_arg_val<uint32_t>(2);
    const uint32_t c0_addr = get_arg_val<uint32_t>(3);
    const uint32_t c1_addr = get_arg_val<uint32_t>(4);
    const uint32_t block0 = get_arg_val<uint32_t>(5);
    const uint32_t nblocks = get_arg_val<uint32_t>(6);
    const auto da = TensorAccessor(d_args, d_addr, DISP_BYTES);
    const auto g0 = TensorAccessor(g0_args, g0_addr, L0 * STICK);
    const auto g1 = TensorAccessor(g1_args, g1_addr, L1 * STICK);
    const auto c0 = TensorAccessor(c0_args, c0_addr, CW0 * STICK);
    const auto c1 = TensorAccessor(c1_args, c1_addr, CW1 * STICK);

    // cb_disp is private scratch: reserved once, never pushed.
    cb_reserve_back(cb_disp, 1);
    const uint32_t disp_l1 = get_write_ptr(cb_disp);
    volatile tt_l1_ptr float* disp = reinterpret_cast<volatile tt_l1_ptr float*>(disp_l1);
    for (uint32_t blk = block0; blk < block0 + nblocks; ++blk) {
        noc_async_read(da.get_noc_addr(blk), disp_l1, DISP_BYTES);
        noc_async_read_barrier();
        cb_reserve_back(cb_geo, GEO_PAGES);
        cb_reserve_back(cb_corr, CORR_PAGES);
        cb_reserve_back(cb_frac, FRAC_TILES);
        const uint32_t geo = get_write_ptr(cb_geo);
        const uint32_t corr = get_write_ptr(cb_corr);
        const uint32_t frac = get_write_ptr(cb_frac);
        for (uint32_t p = 0; p < 32; ++p) {
            const uint32_t n = blk * 32 + p;
            const float d = disp[(p >> 4) * 512 + (p & 15) * 16];
            const float w = static_cast<float>(n % W);
            for (uint32_t l = 0; l < 2; ++l) {
                const float x = l ? d * 0.5f : d;
                const float y = (l ? w * 0.5f : w) + static_cast<float>(PAD) - x;
                const int32_t ix = ifloor(x), iy = ifloor(y);
                if (l) {
                    window(g1, n, ix - static_cast<int32_t>(RADIUS), GWIN, L1, geo + GEO_LVL + p * GWIN * STICK);
                    window(c1, n, iy, CWIN, CW1, corr + CORR_LVL + p * CWIN * STICK);
                } else {
                    window(g0, n, ix - static_cast<int32_t>(RADIUS), GWIN, L0, geo + p * GWIN * STICK);
                    window(c0, n, iy, CWIN, CW0, corr + p * CWIN * STICK);
                }
                put_frac(frac + (2 * l) * FRAC_BYTES, p, x - static_cast<float>(ix));
                put_frac(frac + (2 * l + 1) * FRAC_BYTES, p, y - static_cast<float>(iy));
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_geo, GEO_PAGES);
        cb_push_back(cb_corr, CORR_PAGES);
        cb_push_back(cb_frac, FRAC_TILES);
    }
}
