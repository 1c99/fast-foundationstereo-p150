# C-Fast-FoundationStereo on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

The whole forward is one metal trace. On every gate-split scene the traced disparity equals the untraced one bit for bit, in both profiles (`trace_check` in `bench.json`). The host decodes, crops and normalises the images and reads the disparity back; every network stage runs on the device.

## Traced forward and Python call

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward on the device, inputs on the device (p50, N=20) | 241.0 | 242.2 | ms |
| Traced forward, fastest of N=20 | 240.8 | 242.0 | ms |
| Traced forward, slowest of N=20 | 241.1 | 242.3 | ms |
| Python `predict` with host pre-processing, upload and read-back (p50, N=20) | 258.2 | 259.4 | ms |

Source: [`bench.json`](../packaging/evidence/p150/wavefive-r7-9700x/bench.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## The speed-up of 2026-12-18

Two data-movement fixes found with a device op profile (`code/scripts/profile_ops.py`): the trilinear x4 matmuls fold their batch axis into the rows, and the lookup grids are untilized before their reshape. Every v2 device output is bit-identical before and after, and no accuracy verdict changed (`speed/README.md`).

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward before the fixes (p50, N=20) | 266.8 | 268.0 | ms |
| Traced forward with both fixes, same A/B run (p50, N=20) | 241.0 | 242.2 | ms |

Source: [`speed/speed_ab.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/speed_ab.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Served request

One `POST /predict` of the shipped synthetic pair (base64 PNGs in JSON, a 16-bit disparity PNG out) by the served smoke test, uvicorn on the same host.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Request total, client side (N=1) | 310 | 311 | ms |
| Model time inside the request (N=1) | 258 | 260 | ms |
| Server boot to ready, weights cached | 3896 | 3937 | ms |

Source: [`smoke.tt.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.accurate.json), [`smoke.tt.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- The two profiles differ only in math fidelity and run at the same speed within about 1 %: on the p150a this network is bound by data movement, not by math. `speed/profile.after.json` breaks the device kernel time down by op.
- No GPU was measured. The `cpu_fp32` backend is the accuracy reference, not a speed baseline.
