# Device profile and speed levers (2026-12-18)

- `profile.before.json`: device kernel time of one eager forward (`accurate`, gate scene `delivery_area_1l`) at the
  previous HEAD, by op code and the 25 slowest ops (`code/scripts/profile_ops.py`; 2,620 programs, 265.6 ms of
  kernel time against the 267.9 ms traced replay, so the forward is device bound). Top op codes: grid_sample
  41.6 ms (32 calls), conv3d 34.1 ms (49), reshape 32.5 ms (120), matmul 23.3 ms (218), concat 22.7 ms (115),
  binary 20.7 ms (360), tilize 19.8 ms (155). The slowest single op was the W-axis matmul of `trilinear_x4` on
  5 cores (8.6 ms); the tiled reshape of each lookup grid to N one-row tiles cost about 0.4 ms, 32 times.
- `speed_ab.json`: the gated A/B. Each variant ran `bench.py`, `cleanroom_v2.py device`, `controls`, `score` and the
  frozen `test_e2e_device.py` in its own copy of the repo, one after another on the card.
  - A: fold the batch axis of the trilinear matmuls into the rows: 267.97 -> 259.94 ms (`accurate`).
  - A + B: also untilize the lookup grids before the reshape: 242.16 ms (`accurate`), 241.02 ms (`fast`).
  - Both: all 47 v2 device output files bit-identical to the base run, all 68 v2 rows with unchanged verdicts
    (the first v2 result, port FAIL with 27 of 28 `accurate` rows PASS, is unchanged), negative controls still
    fail as required, frozen e2e gates `1 passed, 3 xfailed` (the known failures), trace == eager.
- `profile.after.json`: the same profile with A + B (2,588 programs, 239.7 ms of kernel time).

Kept: A and B. The shipped `../bench.json` and smoke tests were re-run on the committed code.

## Profile by model stage (2026-12-18, after A + B)

- `profile.stages.json`: `profile_ops.py` with stage signposts, `accurate`, gate scene `delivery_area_1l`, the
  second of two eager forwards after the compile forward. 2,588 programs, 239.70 ms of device kernel time, no
  missing device records. Each op carries its stage path, core count, tensor shapes and tensor bytes (padded
  shapes; L1-sharded tensors count too, so bytes / time is not DRAM bandwidth for sharded ops or for
  `grid_sample`, which reads a small part of its input).
- `profile.stages.bench.json`: `bench.py --profile accurate` right after it, same code: traced replay 242.17 ms
  median of 20 (242.07 to 242.31), trace == eager on every gate scene. Kernel time is 99.0% of the traced replay.
  The end-to-end row of that run is not a speed number: a CPU build ran on the host at the same time.
- By stage (ms of 239.70): cost_filter 68.27 (of it deconv3d 17.59, trilinear_x4 3.15), geo_lookup 58.01
  (8 iterations, 7.25 ms each), update 22.70, geo_init 21.83, backbone 21.81, gwc_volume 18.97, context_upsample
  8.47, concat_volume 7.04, classifier 6.19, other 5.06, soft_argmin 1.34.
- Data-movement op codes (tilize/untilize, reshape, permute, transpose, pad, concat, slice, sharded copies, halo,
  fold, typecast): 109.90 ms, 45.8%. `grid_sample` (41.57 ms) is a gather and is counted as compute here.
