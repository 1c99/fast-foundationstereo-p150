# fast-foundationstereo-p150: gate pre-registration

Status: registered 2026-12-15, before any device measurement of this port. It applies the tt-med accuracy gates v2
(`GATES_V2_PREREG.md` of tt-med-common 0.2.0, vendored under `code/tt_ffs/_vendor/tt_med_common`) to this port and
fixes the port's inputs, splits, metrics and side checks. Nothing in this file may change after the first device
number exists. A change needs a new file with a new version, committed before its own measurements, and the results
of this version stay as measured.

## 1. Rule
Every gate row is evaluated by `tt_med_common.gates_v2.evaluate`:

    e_ref = d(m(ref_bf16, ref_fp32)),  d_dev = d(m(device, ref_fp32)),  PASS iff d_dev <= 1.5 * e_ref + floor(type)

with the distances, floors and the NO-DATA, INCONCLUSIVE, FAIL and PASS order of that file. A row whose reference is
missing, off the manifest sha256 or made off the canonical environment is INCONCLUSIVE. A FAIL is published as a FAIL.

## 2. Inputs and splits
- Data: the ETH3D low-res two-view training scenes (27 scenes, images and ground truth). Used internally for
  evaluation only; no image, ground truth or derived image is committed, only metrics.
- The scene list sorted by name (`code/scripts/eth3d.py` `SCENES`). Gate split: `SCENES[0::3]` (9 scenes).
  Held-out split: `SCENES[1::3]` (9 scenes). `SCENES[2::3]` is not used.
- Every pair is fitted to 480 x 640 without resampling (`tt_ffs.host.preprocess.prepare`): a centred crop where the
  image is larger, replicate padding on the bottom and right where it is smaller, then ImageNet normalisation. The
  references and the device get the identical float32 tensors.
- Run settings: max disparity 192 (48 levels at 1/4 resolution), 8 refinement iterations, GWC feature normalisation
  on. These are NVIDIA TAO's production settings for this checkpoint.

## 3. References and gated metrics
- `ref_fp32`: NVIDIA TAO's Apache-2.0 `FastFoundationStereo` at tao-pytorch `e57dec31`, loaded with TAO's own
  checkpoint loader, fp32, on the WAVEFIVE CPU in the canonical environment (torch 2.11.0+cpu of the tt-metal
  Python environment, AVX2, 8 threads).
- `ref_bf16`: the same code after `model.to(torch.bfloat16)` with bf16 inputs. Upstream deliberately runs the
  geometry lookup and the running disparity in fp32 and relies on CUDA autocast to cast them back; on the CPU the
  update block and the upsampling head cast their floating inputs to bf16 (`code/scripts/tao_ref.py` `to_bf16`).
- One manifest entry per (role, stage, split), `sample` = stage name: the stage's outputs of every scene of the
  split, stacked in scene order.

| stage | tap | gated metric (type) | over |
| --- | --- | --- | --- |
| S1 backbone | the four feature maps (x4, x8, x16, x32), left and right | `feat_x4_pcc`, `feat_x8_pcc`, `feat_x16_pcc`, `feat_x32_pcc` (similarity) | every element |
| S2 volumes | the combined GWC + concat volume, 32 x 48 x 120 x 160 | `volume_pcc` (similarity) | every element |
| S3 cost filtering | the classifier logits (48 x 120 x 160); the soft-argmin initial disparity | `logits_pcc`, `init_disp_pcc` (similarity) | every element |
| S4 refinement | the 1/4-resolution disparity after iterations 1, 4 and 8 | `disp_q_it1_pcc`, `disp_q_it4_pcc`, `disp_q_it8_pcc` (similarity) | every element |
| S5 output | the full-resolution disparity | `disp_pcc` (similarity), `disp_nrmse` (relative_error), `disp_1px_agreement`, `disp_3px_agreement` (agreement) | pixels inside the image window |

Definitions (`code/tt_ffs/metrics.py`): PCC is Pearson correlation in float64 over the stacked elements.
`disp_nrmse` is RMSE(device - ref) / std(ref). `disp_kpx_agreement` is the fraction of pixels with
|device - ref| <= k px. All type names follow `METRIC_TYPE_RULES`; no override file is needed.

Rows: every (profile, split, metric) for the profiles `accurate` and `fast` and the splits `gate` and `heldout`. A
stage that a profile runs on the host instead of the device is named in the evidence, and its rows are still scored.

## 4. Side checks (reported, not v2 gates)
- **Ground truth.** EPE in px, bad-1, bad-2 (fraction with error > 1 or 2 px) and KITTI-style D1 (> 3 px and > 5 %)
  on the non-occluded ground-truth pixels inside the window, for the device and for both references.
- **Negative controls.** Run with the `accurate` profile on the gate split, scored against the same `ref_fp32` with
  the same bounds. Each must make the S5 verdict FAIL: (N1) left and right swapped; (N2) the GWC right-feature shift
  off by one pixel; (N3) GWC feature normalisation off. A control whose S5 rows all pass is reported as a broken
  control, and the port verdict is not PASS.
- **Trace.** Where a forward is captured as a trace, the traced disparity equals the eager disparity bit for bit on
  every gate-split scene.
- **Speed.** Milliseconds per pair at 480 x 640 with 8 iterations: the median of 20 traced runs after 3 warm-up runs,
  device time from the uploaded normalised pair to the disparity on device, and separately the end-to-end time with
  host pre-processing, upload and read-back. A host stage counts in both.

## 5. Profile choice
`default_profile` is `fast` if every `fast` row of the gate split passes, else `accurate`. The held-out split never
chooses.
