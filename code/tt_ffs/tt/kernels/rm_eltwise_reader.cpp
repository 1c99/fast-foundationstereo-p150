// SPDX-License-Identifier: Apache-2.0
// Row-major eltwise, reader (NCRISC). A DRAM-interleaved tensor keeps page i in bank i % NB at row i / NB, the rows
// of one bank back to back, so the 32 pages (row0 + k) * NB + bank, k < 32, are one contiguous [32 x C] run: one NoC
// read per unit. Unit u is bank u % NB, rows 32 (u / NB) onward, so a core's run of units cycles over the banks; a
// bank's last unit may be short (len < 32), and the stale tail of its CB slot is computed on and never written.
// GATE: the gate page of volume page i is i % HW, read in runs that stay adjacent in one bank until i crosses a
// multiple of HW.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_b = get_compile_time_arg_val(1);
constexpr uint32_t MODE = get_compile_time_arg_val(2);
constexpr uint32_t PAGE = get_compile_time_arg_val(3);
constexpr uint32_t NB = get_compile_time_arg_val(4);
constexpr uint32_t N = get_compile_time_arg_val(5);
constexpr uint32_t K = get_compile_time_arg_val(6);
constexpr uint32_t HW = get_compile_time_arg_val(7);
constexpr auto a_args = TensorAccessorArgs<8>();
constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

constexpr uint32_t GATE = 3, ADD = 4, ADD_RELU = 5;
constexpr uint32_t UNIT_BYTES = 32 * PAGE, TILES = UNIT_BYTES / 2048;
static_assert(NB == NUM_DRAM_BANKS, "host and device disagree on the DRAM bank count");

FORCE_INLINE uint32_t unit_len(uint32_t u, uint32_t& page0) {
    const uint32_t bank = u % NB;
    const uint32_t row0 = (u / NB) * 32;
    const uint32_t rows = bank < N ? (N - bank + NB - 1) / NB : 0;
    page0 = row0 * NB + bank;
    return rows > row0 ? (rows - row0 < 32 ? rows - row0 : 32) : 0;
}

template <typename Acc>
FORCE_INLINE void gather_gate(const Acc& g, uint32_t page0, uint32_t len, uint32_t dst) {
    uint32_t p = page0 % HW, start = p, k0 = 0;
    for (uint32_t k = 1; k < len; ++k) {
        p += NB;
        if (p >= HW) {
            noc_async_read(g.get_noc_addr(start), dst + k0 * PAGE, (k - k0) * PAGE);
            p -= HW;
            start = p;
            k0 = k;
        }
    }
    noc_async_read(g.get_noc_addr(start), dst + k0 * PAGE, (len - k0) * PAGE);
}

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t nu = get_arg_val<uint32_t>(3);
    const auto a = TensorAccessor(a_args, a_addr, PAGE);
    const auto b = TensorAccessor(b_args, b_addr, PAGE);
    constexpr bool two = MODE == GATE || MODE == ADD || MODE == ADD_RELU;
    for (uint32_t u = u0; u < u0 + nu; u += K) {
        const uint32_t n = u0 + nu - u < K ? u0 + nu - u : K;
        cb_reserve_back(cb_a, n * TILES);
        const uint32_t la = get_write_ptr(cb_a);
        uint32_t lb = 0;
        if constexpr (two) {
            cb_reserve_back(cb_b, n * TILES);
            lb = get_write_ptr(cb_b);
        }
        for (uint32_t j = 0; j < n; ++j) {
            uint32_t page0;
            const uint32_t len = unit_len(u + j, page0);
            if (len == 0) {
                continue;
            }
            noc_async_read(a.get_noc_addr(page0), la + j * UNIT_BYTES, len * PAGE);
            if constexpr (MODE == GATE) {
                gather_gate(b, page0, len, lb + j * UNIT_BYTES);
            } else if constexpr (two) {
                noc_async_read(b.get_noc_addr(page0), lb + j * UNIT_BYTES, len * PAGE);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, n * TILES);
        if constexpr (two) {
            cb_push_back(cb_b, n * TILES);
        }
    }
}
