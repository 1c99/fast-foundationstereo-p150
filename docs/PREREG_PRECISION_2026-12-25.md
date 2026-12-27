# Pre-registration: the split-precision `accurate` front, scored on a fresh held-out sample

Status: written and committed on 2026-12-24 (KST) for the 2026-12-25 run, before any reference or device output
exists for the scenes below. It holds no measured value on them. Nothing here edits `docs/GATES_PREREG.md`, the
accuracy check v2 (tt-med-common `GATES_V2_PREREG.md`, vendored), `eval/v2/bounds.json`, a frozen gate or a
recorded result.

## 1. Background and hypothesis

The v2 result on record is **FAIL** (`0823acc`, 2026-12-15, `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/
results.json`). `accurate` passed 27 of 28 rows; the failing row is `accurate/heldout/disp_pcc`, d_dev 1.2406e-4
against a bound of 1.0727e-4 (1.157 of the bound). `fast` fails 22 of 28 rows. That record stays FAIL whatever this
run shows.

A diagnosis (2026-12-24, `ports/.audit/autonomous-2026-12-25/fail-fast-foundationstereo-p150/ROOTCAUSE.md`, not in
this repository) traced the `accurate` row to bf16 precision in the front (backbone, cost volume, cost filtering,
classifier): about one bf16 ulp of logit error tilts the initial disparity of one ambiguous region, and the 8 GRU
iterations amplify it into a blob. The change below was built on the 9 gate (development) scenes only.

**H.** With the split-precision front, `accurate` passes the frozen v2 rule on every row of a fresh held-out sample
and on every row of the gate split, no row that the base code passes on the fresh sample turns into a FAIL, and the
negative controls still fail.

## 2. The change under test

- Base: `e37f8c1` (local main, the device code of the public v0.3.0 round-2 kernels).
- New: this commit. Its `code/tt_ffs/` differs from `af302bd` (the arena change, "accurate: split-precision front")
  only by two new host tests; `code/scripts/` adds the host oracle (`diag_split_front.py`, `diag_hybrid.py`) and the
  runner of this file (`prereg_precision.py`). Neither script is imported by the model.
- What `af302bd` changes, in `accurate` only (`Profile.front = "split"`): the front keeps fp32 activations, and each
  of its convs and matmuls runs on the bf16 halves of activations and weights (hi*hi + hi*lo + lo*hi at HiFi4, fp32
  accumulation; `code/tt_ffs/tt/split.py`, conv3d's fp32 operand split). Layer norm, softmax and the soft-argmin of
  the front use eltwise and reduce ops that keep fp32. The context convs, the refinement and all of `fast` are
  unchanged (bf16).
- The change was chosen on the gate split alone (`packaging/evidence/p150/wavefive-r7-9700x/split-front-2026-12-24/`:
  14 of 14 rows PASS before and after). It is fixed by this commit; no result of this run can change it.

## 3. The fresh sample

- **Pool:** the 27 ETH3D two-view training scenes, sorted by name (`code/scripts/eth3d.py` `SCENES`).
- **Excluded:** the gate split `SCENES[0::3]` and the held-out split `SCENES[1::3]` (`docs/GATES_PREREG.md` section 2),
  which were used for gating, development, the 2026-12-24 diagnosis and the arena runs.
- **Rule:** take every remaining scene, `SCENES[2::3]`, in sorted order. `docs/GATES_PREREG.md` section 2 states
  that this third "is not used"; the diagnosis kept it untouched for this purpose.

| # | scene | # | scene | # | scene |
|---|---|---|---|---|---|
| 0 | `delivery_area_2l` | 3 | `electro_3s` | 6 | `playground_3s` |
| 1 | `delivery_area_3s` | 4 | `forest_2s` | 7 | `terrains_1l` |
| 2 | `electro_2l` | 5 | `playground_2l` | 8 | `terrains_2s` |

- **Prior use** (checked 2026-12-24 before this commit): none of the 9 names appears outside `eth3d.py` in this
  port's repositories and worktrees, the autonomous-run audit notes or the memory notes, nor in the log, JSON, Python,
  shell, Markdown and text files of the card PC's job folders, this port's data folder and its checkout there. No
  reference, device output or metric of them exists.
- After this run, all 27 scenes of the set are used. A later scored change needs a new sample source (owner
  decision).

## 4. Measurement (WAVEFIVE PC, p150a, `code/scripts/prereg_precision.py` at this commit)

1. **References.** `prereg_precision.py refs OUT` on the WAVEFIVE CPU in the canonical environment (GATES_V2_PREREG
   section 5: `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch
   2.11.0+cpu), with a clean tree at this commit, in a 12 GB memory scope (a harness dry run on one gate scene
   peaked at 2.7 GB resident; above 12 GB the step would go under `~/.ram.lock`). `ref_fp32` and `ref_bf16` are made by
   `tao_ref.build`, `tao_ref.to_bf16` and `tao_ref.run`, unchanged, exactly as `make_refs.py` makes the frozen
   references (including its known bf16 S4 tap behaviour, ROOTCAUSE section 4). Inputs and settings as
   `docs/GATES_PREREG.md` section 2 (480 x 640 fit, max disparity 192, 8 iterations, GWC normalisation on).
2. **Bounds.** `prereg_precision.py bounds OUT` computes every fresh row's e_ref and bound from the references alone.
   The fresh manifest (`eval/fresh-2026-12-25/reference_manifest.fresh.json`), the scene windows and these bounds are
   committed **before the first device run on a fresh scene**. The gate split keeps the frozen `eval/v2/bounds.json`
   and the frozen references of `eval/v2/reference_manifest.v2.json`.
3. **Device runs** (each under `~/.p150.lock`, `nice`, a timeout), one process per tree and step:
   - base: `accurate` and `fast` on the fresh split (taps saved); `fast` on the gate split (stage hashes only).
   - new: `accurate` on the fresh and on the gate split, each with the trace check; `fast` on the fresh split (taps
     saved) and on the gate split (hashes only); the controls N1 to N3 (`docs/GATES_PREREG.md` section 4) with
     `accurate` on the gate split.
   - Device runs on the gate split may start after this commit; runs on fresh scenes start after step 2's commit.
4. **Score.** `prereg_precision.py score OUT --gate-root <checkout with the frozen gate references>`: every
   (tag, profile, split) run against `ref_fp32` with `gates_v2.evaluate`, unchanged:
   `PASS iff d_dev <= 1.5 * e_ref + floor(type)`, over the 14 metrics of `docs/GATES_PREREG.md` section 3
   (feat_x4..x32, volume, logits, init_disp, disp_q_it1/4/8 PCC; disp PCC, NRMSE, 1 px and 3 px agreement), with the
   distances, floors and the NO-DATA / INCONCLUSIVE / FAIL / PASS order of `gates_v2`. A reference off its manifest
   sha256 or off the canonical environment, or a bound that differs from the one committed in step 2, makes its rows
   INCONCLUSIVE. Bounds and score run on the WAVEFIVE CPU under `~/.ram.lock` in a 24 GB scope.
5. **Speed** (reported, not gated): `prereg_precision.py speed`, `accurate`, traced, gate scene 0, the median of 20
   replays after 3 warm-ups, plus end to end; base, new, base, new, in that order.

## 5. What counts as PASS

The verdict of this pre-registration is computed by `criteria()` in the runner:

| # | criterion |
|---|---|
| C1 | all 14 rows of new `accurate` on the fresh split PASS |
| C2 | all 14 rows of new `accurate` on the gate split PASS (frozen bounds) |
| C3 | no row PASS -> FAIL: every fresh row that base `accurate` or base `fast` passes, the new code passes too; new `fast` has the same stage hashes as base `fast` on the gate split |
| C4 | each control N1, N2, N3 makes the S5 (disp) verdict FAIL against the gate bounds |
| C5 | every reference verifies against its manifest, the host was canonical, and the scored bounds equal the committed ones |

- **PASS:** C1 to C5 hold.
- **FAIL:** a row of C1 or C2 is FAIL, or C3 finds a PASS -> FAIL row.
- **INCONCLUSIVE:** otherwise (a run or row is missing, a row is INCONCLUSIVE or NO-DATA, a control is broken, the
  `fast` gate hashes differ, or C5 fails).

`fast` is not part of H: its code is unchanged, and its rows are reported. The recorded failing row,
`accurate/heldout/disp_pcc`, cannot be re-scored here (its scenes are frozen). C1 asks the fresh analogue of it and
of every other row to pass. Whether base `accurate` would also pass on the fresh split is reported, not gated: a PASS
where base also passes says the new `accurate` passes on fresh data, not that its margin was needed there.

## 6. Reported, not gated

- d_dev / bound of every row for base and new; the expectation is a lower d_dev on every front row.
- Per scene: 1 - PCC of the disparity against `ref_fp32` and the pixels more than 1 and 3 px off, for base, new and
  `ref_bf16`.
- Ground truth (EPE, bad-1, bad-2, D1 on non-occluded pixels) for both trees and both references.
- Trace equals eager, bit for bit, for new `accurate` on both splits (`docs/GATES_PREREG.md` section 4).
- Speed (section 4, step 5). The arena measured 135.3 -> 331.9 ms traced on 2026-12-24.

## 7. Run rules

- Harness dry runs before this commit used the gate split only, at most 2 scenes, and scored nothing
  (`code/scripts/prereg_precision.py` at `1266fd0`, 2026-12-24 17:37-17:50 KST).

- One scored run. If a step crashes before it writes its output, it may be rerun at the same commit; the rerun is
  recorded. A code change after the first scored output invalidates the run, and the result says so.
- Disk: every step refuses to start below 85 GB free; below 80 GB the run stops and is reported as BLOCKED.
- A hung card ("NOC0 is hung") is reset once (`tt-smi -r 0` under the lock) and the step retried once.
- The result is committed as measured, PASS or FAIL, with the device tensors left on the card PC (git-ignored, not
  committed) and the manifests, bounds, results and logs committed under
  `packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/` and `eval/fresh-2026-12-25/`.
- Nothing is merged, published or released by this run. A PASS does not change the v2 verdict on record; replacing
  `accurate` (2.45x slower in the arena) or adding a separate profile is the owner's decision.
