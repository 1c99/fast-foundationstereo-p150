# Round 2: three more kernels and one conv3d setting (2026-12-22)

Final code: `e99a24e`. Baseline: `main` at `5f4fdc6`. tt-metal `18b718f8`, worker dispatch, one p150a, 480x640,
8 iterations. The files one level up and in `../kernel/` are the record of the earlier code and are unchanged.

## Speed

`ab_rr.json`: `bench.py` in pinned checkouts, order `main`, `all`, `rr` in every round, 3 card holds x 2 rounds = 6 runs
per side, 20 replays per run after 3 warm-ups. Median of the 6 run medians, with the range of the run medians.
`rr` is the final code. `all` is `b9ade2a`, the same code before the last lever.

| profile | measurement | main | final | paired delta |
|---|---|---:|---:|---:|
| accurate | traced forward, inputs on the device | 183.00 ms (182.99 to 183.04) | 135.22 ms (135.21 to 135.23) | -47.79 ms |
| accurate | whole call: pre-processing, upload, forward, read-back | 200.24 ms (199.95 to 200.55) | 152.37 ms (151.89 to 152.57) | -47.75 ms |
| fast | traced forward, inputs on the device | 181.80 ms (181.77 to 181.84) | 134.21 ms (134.18 to 134.23) | -47.60 ms |
| fast | whole call | 199.03 ms (198.77 to 199.21) | 151.20 ms (150.99 to 151.75) | -47.83 ms |

Trace == eager on the 9 gate scenes in every run, and no op ran on the host.

### Per lever (traced forward, difference of the two sides' medians, 6 runs x 20 replays per side)

| lever | commit | accurate | fast | file, sides |
|---|---|---:|---:|---|
| fused cost-volume kernel | `df424b2` | -24.70 ms | -24.55 ms | `ab_levers.json`, `vol` against `main` |
| row-major eltwise kernel | `609062d` | -13.34 ms | -13.27 ms | `ab_levers.json`, `comb` against `vol` |
| 8x8x16 conv3d blocks at full resolution | `38c32ac` | -1.54 ms | -1.54 ms | `ab_levers.json`, `block` against `comb` |
| pixel-shuffle kernel | `b9ade2a` | -2.70 ms | -2.80 ms | `ab_final.json`, `all` against `block` |
| units walk the DRAM banks in turn | `e99a24e` | -5.48 ms | -5.45 ms | `ab_rr.json`, `rr` against `all` |
| rejected: 4x4x16 blocks on the stride-2 conv3d layers | not in this code | +1.67 ms | +1.70 ms | `ab_final.json`, `s2` against `all` |

`block` was measured at `bc17e27`, whose files equal those of `38c32ac`. One `block` run in `ab_final.json` has a
whole-call median of 220.4 ms (`fast`) where the other five are near 160 ms. It is kept in the file. Its traced forward
was normal.

### Kernel time

- `profile.stages.json`: `profile_ops.py`, `accurate`, one forward. 2,013 programs (was 2,412) and 133.28 ms of device
  kernel time (was 180.96 ms), with 0 missing device records. The kernel-time saving, 47.69 ms, agrees with the replay's 47.79 ms.
  `python -m tracy -r` itself exits 1 in its report step, the known issue `profile_ops.py` documents, so the summary
  reads the raw logs. `fast` was not profiled.
- `kernel_time_volume.json`: the cost-volume kernel alone, 1.413 ms (p10 1.412, p90 1.414, 50 samples). With its ttnn
  preparation, 2.65 ms traced wall time.
- `kernel_time_rm_eltwise.json`: the row-major eltwise kernel before (v1) and after (v2) the bank walk, order v2, v1,
  v2, v1 in one card hold, 50 samples each, full resolution. relu 0.439 and 0.442 to 0.273 ms, gate 0.913 and 0.912 to
  0.427 ms, add 0.922 and 0.923 to 0.385 ms.

## Correctness

- `compare.accurate.txt`, `compare.fast.txt`: every stage tap of the final code against `main`, 2 gate scenes, 44 rows
  per profile, `ALL_BIT_IDENTICAL`.
- `tests_kernels.log`: the device tests of the four kernels, 44 passed. `tests_host.log`: the host tests.
- `tests_gates.log`: the frozen gates, `1 passed, 3 xfailed`, the known failures.
- `cleanroom-v2/`: `cleanroom_v2.py device`, `controls` and `score` at `e99a24e`. `results.json` equals
  `../cleanroom-v2-fused-lookup/results.json`, 68 of 68 rows. The port verdict is still **FAIL**, with 27 of 28 `accurate`
  rows PASS, and all three negative controls fail as required.

## Not measured

- The served container. The HTTP request was measured later the same day, outside a container (`../smoke.tt.*.json`).
- Other resolutions or iteration counts. The kernels were tested at the shapes of the 480x640 model.
- Any card other than this p150a.
