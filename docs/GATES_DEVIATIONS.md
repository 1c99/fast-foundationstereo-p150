# fast-foundationstereo-p150: deviations from the gate pre-registration

Added 2026-12-15, after the v2 run. `docs/GATES_PREREG.md` is unchanged since its commit (`f2de28f`, 16:18) and is
not edited here. Neither deviation changes a verdict: the published result stays FAIL, measured as described below.

## D1. How `ref_bf16` casts its inputs

- **Prereg text (section 3).** `model.to(torch.bfloat16)` with bf16 inputs, plus input casts to bf16 on the update
  block and the upsampling head.
- **What the references used.** `code/scripts/tao_ref.py` `to_bf16` at `95af4a5` (the manifest's `port_commit`):
  the same, plus a forward pre-hook on every leaf layer with bf16 weights that casts its floating inputs to bf16.
- **Why.** Upstream builds some tensors in fp32 on purpose (the Fourier position code, the geometry lookup, the
  running disparity) and relies on CUDA autocast to cast them at the next layer. The WAVEFIVE PC has no CUDA device,
  so the per-layer cast is the CPU stand-in for autocast.
- **When.** Commit `a431c39` (17:18). That was after the prereg and after the first device forwards (`eff72bc`,
  16:41). Those device forwards were scored only against the port's own fp32 CPU model
  (development records, not in this release), never against the references or a bound. No new prereg version was written.
- **Effect.** `e_ref`, and so every bound in `eval/v2/bounds.json`, comes from references made with the per-layer
  cast. Bounds under the narrower cast of the prereg text were not computed.

## D2. When the bounds were frozen

- **What was claimed.** `eval/v2/bounds.json` was described as frozen "before any v2 device run", and `0823acc` as
  the "first complete v2 run". Both statements were wrong.
- **What happened.** Before the bounds were committed (19:33:49), the v2 runner (`code/scripts/cleanroom_v2.py
  device`) ran twice on the p150 in a scratch copy of the repo: `accurate` at 18:30 and `fast` at 18:59. In
  development, those outputs were scored against bounds computed from the gate-split references, which existed from
  18:46 while the held-out references were still being computed. Commit `54fa029` (19:00) already used that scoring.
- **Why the verdict is unaffected.** The bounds are a fixed function of the references: K and the type floors come
  from the vendored, unchanged `gates_v2`, and `freeze_gates.py` has no device input. The committed run (19:34)
  reproduces the device tensors of the 18:30 and 18:59 passes bit for bit. All 44 files
  (`{accurate,fast}.{gate,heldout}.<11 stages>`) have the same sha256 in both runs. Examples:

  | tensor | sha256 |
  | --- | --- |
  | `accurate.gate.disp` | `be0fa7dd5d6d777b419b925f3b869f27dd2dfcb03c3e98fb08b0c3a477e8084e` |
  | `accurate.heldout.disp` | `346a1e53875898f2ab33b8f0ce4371dfcaf4ab3a98813e8c2eba32240920f036` |
  | `fast.gate.disp` | `dc2a7edd8da73f60e15e1e42aa362cf33afb605ec906eba42e569e26bfa6f64d` |
  | `fast.heldout.disp` | `603d495022f9238078af10282da91911dfa2cf747161b8aa083d1c546ee46f71` |
  | `accurate.gate.feat_x4` | `a5bd83da368288cdbcb095996af55cde9bf42c50d090c6e644e4e19ffd948b97` |

- **What changed.** `freeze_gates.py` now refuses to overwrite a frozen `bounds.json`. A later evaluation must commit
  its bounds before its first device run.
