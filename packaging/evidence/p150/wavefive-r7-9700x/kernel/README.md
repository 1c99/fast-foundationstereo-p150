# Fused geo-lookup kernel (2026-12-19)

The refinement loop's lookup (per iteration: four `grid_sample` calls, the grid arithmetic, the layout changes and a
concat, 23 programs) is one `ttnn.generic_op`: `code/tt_ffs/tt/lookup_kernel.py` with
`kernels/lookup_{reader,compute,writer}.cpp`. `geo_init` lays its sources out one row-major page per pixel. tt-metal
`18b718f8`, worker dispatch (11 x 10 grid), the profiler header reads `CHIP_FREQ[MHz]: 1350`.

## Correctness

- `tests_host.log`, `tests_device.log`: `code/tt_ffs/tests/test_lookup_kernel_{host,device}.py` on the committed code.
  The oracle is `code/tt_ffs/reference/lookup_windows.py`; it equals `TorchOps.geo_lookup` (`_tent`) within 1e-5 and
  an independent reference of the staged windows bit for bit.
  - Reader (M2): the staging rows and the four fraction columns of block 0 equal the oracle bit for bit, 2 captured
    gate scenes x 8 iterations; the same check at disparity + 1 mismatches.
  - Compute (M3, M4): every output element within 1 bf16 ulp of the oracle rounded to bf16, the oracle's exact
    zeros exactly 0, edge disparities included (negative, integer, just below L - 1, above L).
  - Full grid (M5): all 19,200 pixels x 640 columns, both scenes, 8 iterations, and random disparities in
    [-10, 60]: within 1 bf16 ulp, more than 99.99% bit-equal. Against the fp32 `_tent` reference the worst max abs
    error is 0.0311 (kernel) against 0.0646 (`grid_sample` path on the same sources).
- `../cleanroom-v2-fused-lookup/`: `cleanroom_v2.py device`, `controls`, `score` at the kernel commit, written beside
  `../cleanroom-v2/`, which stays the record of the previous code. All 68 rows keep their verdict; the port verdict
  is FAIL with 27 of 28 `accurate` rows PASS, as before; every negative control fails as required. The rows of the
  stages before the lookup score exactly the same values; the disparity rows move by at most 0.00023.
- `test_e2e_device.py` (frozen gates): `1 passed, 3 xfailed`, the known failures.

## Speed

- `kernel_time.json`: the kernel alone on the captured inputs of `delivery_area_1l`, 5 warm-ups then 50 samples.
  Device kernel time **0.319 ms** median (p10 0.315, p90 0.325) per iteration, against the 3.12 ms kill line. The
  reader (NCRISC) runs 0.302 ms of it and the compute and writer end within 0.02 ms after it, so the reader's
  per-pixel index math is the limiter. Traced replay wall time 0.341 ms.
- `speed_ab.json`: `bench.py` in two checkouts, A = `main` (`1f77d5b`) and B = the kernel commit, alternating
  A, B five times, 20 replays per run. Traced forward, median of the 5 run medians:

  | profile | A | B | delta | gain |
  |---|---:|---:|---:|---:|
  | accurate | 242.11 ms (242.09 to 242.17) | 183.01 ms (182.97 to 183.03) | 59.11 ms | 24.4% |
  | fast | 240.94 ms (240.88 to 240.95) | 181.80 ms (181.78 to 181.85) | 59.14 ms | 24.5% |

  Trace == eager on every gate scene in every run. The run-to-run range is under 0.1 ms.
- `profile.stages.json`: `profile_ops.py` on B. 2,412 programs (was 2,588), 180.96 ms of device kernel time (was
  239.70 ms). geo_lookup 2.57 ms for 8 calls (was 58.01 ms), geo_init 18.48 ms (was 21.83 ms), update 22.77 ms
  (was 22.70 ms; `convc1` reads 640 columns instead of 594). The kernel-time saving, 58.74 ms, matches the design's
  arithmetic 8 x (7.248 - 0.319) + 3.31 = 58.74 ms. The replay saves 0.37 ms more, about the dispatch cost of the
  176 programs that are gone.
