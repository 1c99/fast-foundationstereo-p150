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
