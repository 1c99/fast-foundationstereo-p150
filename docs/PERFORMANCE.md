# C-Fast-FoundationStereo on Tenstorrent p150a: performance

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

The whole forward is one metal trace. On every gate-split scene the traced disparity equals the untraced one bit for bit, in both profiles (`trace_check` in `bench.json`). The host decodes, crops and normalises the images and reads the disparity back; every network stage runs on the device.

## This release, run of 2026-12-27

Quiet host, 4 runs of N=20 per profile, alternating with the unreleased development code of the last row (`quiet-2026-12-27/`). Device backend only; the traced output equals the eager one.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward on the device (p50) | 135.31 | 331.85 | ms |
| Python `predict` end to end (p50) | 152.27 | 347.82 | ms |
| Traced forward, the unreleased development code just before this release's change (its `accurate` was already the split-precision profile; its `fast` ran at HiFi2) | 134.21 | 331.84 | ms |

Source: [`quiet-2026-12-27/run.json`](../packaging/evidence/p150/wavefive-r7-9700x/quiet-2026-12-27/run.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Release 0.3.0, 2026-12-22

Columns are the profile names of that date: `fast` ran at HiFi2 (no profile does now) and `accurate` with the bf16 front (the settings `fast` has now).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward on the device, inputs on the device (p50, N=20) | 134.2 | 135.3 | ms |
| Traced forward, fastest of N=20 | 134.1 | 135.2 | ms |
| Traced forward, slowest of N=20 | 134.3 | 135.4 | ms |
| Python `predict` with host pre-processing, upload and read-back (p50, N=20) | 152.4 | 153.2 | ms |

Source: [`bench.json`](../packaging/evidence/p150/wavefive-r7-9700x/bench.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The speed-up of 2026-12-18

Columns are the profile names of that date: `fast` ran at HiFi2 (no profile does now) and `accurate` with the bf16 front (the settings `fast` has now). Two data-movement fixes found with a device op profile (`code/scripts/profile_ops.py`): the trilinear x4 matmuls fold their batch axis into the rows, and the lookup grids are untilized before their reshape. Every v2 device output is bit-identical before and after, and no accuracy verdict changed (`speed/README.md`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before the fixes (p50, N=20) | 266.8 | 268.0 | ms |
| Traced forward with both fixes, same A/B run (p50, N=20) | 241.0 | 242.2 | ms |

Source: [`speed/speed_ab.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/speed_ab.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The fused geo-lookup kernel of 2026-12-19

Columns are the profile names of that date: `fast` ran at HiFi2 (no profile does now) and `accurate` with the bf16 front (the settings `fast` has now). The refinement loop's lookup (per iteration four `grid_sample` calls, the grid arithmetic, layout changes and a concat) is one custom `ttnn.generic_op` (`code/tt_ffs/tt/lookup_kernel.py`). Its output is within 1 bf16 ulp of an fp32 oracle and closer to the fp32 reference than `grid_sample` was. The output is not bit-identical to the previous code, so every gate was rerun: no v2 verdict changed, the negative controls still fail, the frozen e2e gates hold, trace == eager (`kernel/README.md`, `cleanroom-v2-fused-lookup/results.json`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before the kernel, A/B median of 5 runs (N=20 each) | 240.9 | 242.1 | ms |
| Traced forward with the kernel, same A/B | 181.8 | 183.0 | ms |
| The lookup, one iteration, device kernel time (p50 of 50) | not measured | 0.319 | ms |

Source: [`kernel/kernel_time.json`](../packaging/evidence/p150/wavefive-r7-9700x/kernel/kernel_time.json), [`kernel/speed_ab.json`](../packaging/evidence/p150/wavefive-r7-9700x/kernel/speed_ab.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The three kernels and conv3d blocks of 2026-12-22

Columns are the profile names of that date: `fast` ran at HiFi2 (no profile does now) and `accurate` with the bf16 front (the settings `fast` has now). The cost volume, the elementwise ops between the conv3d layers and the pixel shuffle of the transposed conv3d are three more custom `ttnn.generic_op` kernels (`code/tt_ffs/tt/{volume_kernel,rm_eltwise,phase_shuffle}.py`), and the full-resolution conv3d layers use 8x8x16 output blocks. Every stage tap of two gate scenes is bit-identical to the previous code in both profiles, and all 68 accuracy check v2 rows are unchanged (`round2-2026-12-22/README.md`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before, A/B median of 6 runs (N=20 each) | 181.8 | 183.0 | ms |
| Traced forward after, same A/B | 134.2 | 135.2 | ms |
| Python `predict` before, A/B median of 6 runs (N=20 each) | 199.0 | 200.2 | ms |
| Python `predict` after, same A/B | 151.2 | 152.4 | ms |

Source: [`round2-2026-12-22/ab_rr.json`](../packaging/evidence/p150/wavefive-r7-9700x/round2-2026-12-22/ab_rr.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Served request

Columns are the profile names of that date: `fast` ran at HiFi2 (no profile does now) and `accurate` with the bf16 front (the settings `fast` has now). One `POST /predict` of the shipped synthetic pair (base64 PNGs in JSON, a 16-bit disparity PNG out) by the served smoke test, uvicorn on the same host.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Request total, client side (N=1) | 209 | 215 | ms |
| Model time inside the request (N=1) | 151 | 152 | ms |
| Server boot to ready, weights cached | 3522 | 3611 | ms |

Source: [`smoke.tt.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.accurate.json), [`smoke.tt.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- In the measurements of 2026-12-22 and before, the two profiles differed only in math fidelity and ran at about the same speed. Now `accurate` runs its front in split precision and is slower. `round2-2026-12-22/profile.stages.json` breaks the device kernel time of the settings `fast` has now down by op and model stage; data-movement ops are 40 % of it.
- No GPU was measured. The `cpu_fp32` backend is the accuracy reference, not a speed baseline.
