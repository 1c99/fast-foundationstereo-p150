# C-Fast-FoundationStereo on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

The whole forward is one metal trace. On every gate-split scene the traced disparity equals the untraced one bit for bit, in both profiles (`trace_check` in `bench.json`). The host decodes, crops and normalises the images and reads the disparity back; every network stage runs on the device.

## Traced forward and Python call

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward on the device, inputs on the device (p50, N=20) | 181.8 | 183.0 | ms |
| Traced forward, fastest of N=20 | 181.7 | 182.9 | ms |
| Traced forward, slowest of N=20 | 182.0 | 183.2 | ms |
| Python `predict` with host pre-processing, upload and read-back (p50, N=20) | 198.5 | 200.5 | ms |

Source: [`bench.json`](../packaging/evidence/p150/wavefive-r7-9700x/bench.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The speed-up of 2026-12-18

Two data-movement fixes found with a device op profile (`code/scripts/profile_ops.py`): the trilinear x4 matmuls fold their batch axis into the rows, and the lookup grids are untilized before their reshape. Every v2 device output is bit-identical before and after, and no accuracy verdict changed (`speed/README.md`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before the fixes (p50, N=20) | 266.8 | 268.0 | ms |
| Traced forward with both fixes, same A/B run (p50, N=20) | 241.0 | 242.2 | ms |

Source: [`speed/speed_ab.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/speed_ab.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The fused geo-lookup kernel of 2026-12-19

The refinement loop's lookup (per iteration four `grid_sample` calls, the grid arithmetic, layout changes and a concat) is one custom `ttnn.generic_op` (`code/tt_ffs/tt/lookup_kernel.py`). Its output is within 1 bf16 ulp of an fp32 oracle and closer to the fp32 reference than `grid_sample` was. The output is not bit-identical to the previous code, so every gate was rerun: no v2 verdict changed, the negative controls still fail, the frozen e2e gates hold, trace == eager (`kernel/README.md`, `cleanroom-v2-fused-lookup/results.json`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before the kernel, A/B median of 5 runs (N=20 each) | 240.9 | 242.1 | ms |
| Traced forward with the kernel, same A/B | 181.8 | 183.0 | ms |
| The lookup, one iteration, device kernel time (p50 of 50) | not measured | 0.319 | ms |

Source: [`kernel/kernel_time.json`](../packaging/evidence/p150/wavefive-r7-9700x/kernel/kernel_time.json), [`kernel/speed_ab.json`](../packaging/evidence/p150/wavefive-r7-9700x/kernel/speed_ab.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Served request

One `POST /predict` of the shipped synthetic pair (base64 PNGs in JSON, a 16-bit disparity PNG out) by the served smoke test, uvicorn on the same host.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Request total, client side (N=1) | 252 | 257 | ms |
| Model time inside the request (N=1) | 198 | 199 | ms |
| Server boot to ready, weights cached | 3150 | 3174 | ms |

Source: [`smoke.tt.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.accurate.json), [`smoke.tt.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- The two profiles differ only in math fidelity and run at the same speed within about 1 %: on the p150a this network is bound by data movement, not by math. `kernel/profile.stages.json` breaks the device kernel time down by op and model stage.
- No GPU was measured. The `cpu_fp32` backend is the accuracy reference, not a speed baseline.
