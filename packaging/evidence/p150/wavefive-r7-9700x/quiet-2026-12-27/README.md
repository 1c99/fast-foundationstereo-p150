# Quiet run of 2026-12-27 on the test PC's p150a (code `55b6a84`)

The default-profile rule was fixed before the run; the host was quiet (one-minute load below 1.5) at every bench round.

- `speed.summary.device.txt`, `speed.load.device.tsv`: the A/B speed summary (4 runs of N=20 per side and profile) and
  the load at the start of each round. Device backend timings only; the header of each file gives the original's sha256.
- `v2.score.log`: the accuracy check v2 rows of this code on the 18 seen scenes, and its verdict.
- `e2e.log`: the port's end-to-end device test.
- `run.json`: the figures the release pages quote, copied from the files above and from
  `../prereg-fast-fresh-2026-12-26/results.json` (checked by `code/tt_ffs/tests/test_quiet_run_host.py`).
