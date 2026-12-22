// SPDX-License-Identifier: Apache-2.0
// Row-major eltwise, compute (TRISC). The reader's [32 x C] row-major unit is unpacked as C / 32 tiles without a
// tilize: every op here is elementwise, so the face permutation of unpack and pack cancels and each value returns to
// its byte offset. The LLK calls, their order and the 16-bit DEST are those of ttnn's eltwise_sfpu.cpp (relu,
// leaky_relu), binary_ng's eltwise_binary_sfpu_no_bcast.cpp (bf16 multiply, SFPU by default) and
// eltwise_binary_no_bcast.cpp (bf16 add, FPU by default: fast_and_approximate_mode is True for add only), so the
// results are theirs.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_b = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t MODE = get_compile_time_arg_val(3);
constexpr uint32_t TILES = get_compile_time_arg_val(4);
constexpr uint32_t K = get_compile_time_arg_val(5);
constexpr uint32_t SLOPE = get_compile_time_arg_val(6);

constexpr uint32_t COPY = 0, RELU = 1, LEAKY = 2, GATE = 3, ADD = 4, ADD_RELU = 5;
constexpr uint32_t GROUP = 4;

FORCE_INLINE void unary(uint32_t t0, uint32_t n) {
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_a, t0 + i, i);
        if constexpr (MODE == RELU) {
            relu_tile_init();
            relu_tile(i);
        } else {
            leaky_relu_tile_init();
            leaky_relu_tile(i, SLOPE);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb_out);
    }
    tile_regs_release();
}

FORCE_INLINE void add(uint32_t t0, uint32_t n) {
    if constexpr (MODE == ADD_RELU) {
        binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_a, cb_b);
    }
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        add_tiles(cb_a, cb_b, t0 + i, t0 + i, i);
        if constexpr (MODE == ADD_RELU) {
            relu_tile_init();
            relu_tile(i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb_out);
    }
    tile_regs_release();
}

FORCE_INLINE void gate(uint32_t t0, uint32_t n) {
    tile_regs_acquire();
    copy_init(cb_a);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_a, t0 + i, i * 2);
    }
    reconfig_data_format_srca(cb_a, cb_b);
    copy_init(cb_b);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_b, t0 + i, i * 2 + 1);
        mul_binary_tile(i * 2, i * 2 + 1, i * 2);
    }
    reconfig_data_format_srca(cb_b, cb_a);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i * 2, cb_out);
    }
    tile_regs_release();
}

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(0);
    if constexpr (MODE == COPY) {
        return;
    }
    constexpr bool two = MODE == GATE || MODE == ADD || MODE == ADD_RELU;
    if constexpr (MODE == GATE) {
        compute_kernel_hw_startup(cb_a, cb_out);
        copy_init(cb_a);
        mul_binary_tile_init();
    } else if constexpr (two) {
        compute_kernel_hw_startup(cb_a, cb_b, cb_out);
        binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_a, cb_b);
    } else {
        compute_kernel_hw_startup(cb_a, cb_out);
        copy_init(cb_a);
    }
    for (uint32_t u = 0; u < nu; u += K) {
        const uint32_t nt = (nu - u < K ? nu - u : K) * TILES;
        cb_wait_front(cb_a, nt);
        if constexpr (two) {
            cb_wait_front(cb_b, nt);
        }
        cb_reserve_back(cb_out, nt);
        for (uint32_t t = 0; t < nt; t += GROUP) {
            const uint32_t n = nt - t < GROUP ? nt - t : GROUP;
            if constexpr (MODE == GATE) {
                gate(t, n);
            } else if constexpr (two) {
                add(t, n);
            } else {
                unary(t, n);
            }
        }
        cb_push_back(cb_out, nt);
        cb_pop_front(cb_a, nt);
        if constexpr (two) {
            cb_pop_front(cb_b, nt);
        }
    }
}
