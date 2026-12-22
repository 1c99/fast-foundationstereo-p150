// SPDX-License-Identifier: Apache-2.0
// Row-major eltwise, writer (BRISC). Each unit goes back to the page ids it was read from (rm_eltwise_reader.cpp), one
// NoC write of len * PAGE bytes. COPY mode drains the reader's CB directly.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t PAGE = get_compile_time_arg_val(1);
constexpr uint32_t NB = get_compile_time_arg_val(2);
constexpr uint32_t N = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr auto o_args = TensorAccessorArgs<5>();

constexpr uint32_t UNIT_BYTES = 32 * PAGE, TILES = UNIT_BYTES / 2048;

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    const auto o = TensorAccessor(o_args, o_addr, PAGE);
    for (uint32_t u = u0; u < u0 + nu; u += K) {
        const uint32_t n = u0 + nu - u < K ? u0 + nu - u : K;
        cb_wait_front(cb_out, n * TILES);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t v = u + j;
            const uint32_t bank = v % NB;
            const uint32_t row0 = (v / NB) * 32;
            const uint32_t rows = bank < N ? (N - bank + NB - 1) / NB : 0;
            if (rows > row0) {
                const uint32_t len = rows - row0 < 32 ? rows - row0 : 32;
                noc_async_write(l1 + j * UNIT_BYTES, o.get_noc_addr(row0 * NB + bank), len * PAGE);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n * TILES);
    }
    noc_async_write_barrier();
}
