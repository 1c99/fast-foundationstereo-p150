# C-Fast-FoundationStereo on Tenstorrent p150a: accuracy

Port verdict: **FAIL**. `accurate`: 27 PASS, 1 FAIL; `fast`: 7 PASS, 21 FAIL. This committed run is the verdict and is not re-scored. Two earlier development passes of the same runner are disclosed in `docs/GATES_DEVIATIONS.md`. Its profile names are those of its date: its `accurate` has the settings that `fast` has now, and its `fast` ran at HiFi2, which no profile does now.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `96a41cc`.

**The default profile is now `fast` (HiFi4), and it fails one v2 row**: `fast/heldout/disp_pcc`, device 0.99987884
against bf16 CPU 0.99993515, bound 0.00010727 on the distance from 1 ([score log](https://github.com/1c99/fast-foundationstereo-p150/blob/v0.4.0/packaging/evidence/p150/wavefive-r7-9700x/quiet-2026-12-27/v2.score.log)
of the run of 2026-12-27, whose verdict is FAIL as well). Separately, a fresh check of 2026-12-26 on scenes not
used before passes ([result](https://github.com/1c99/fast-foundationstereo-p150/blob/v0.4.0/packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26/results.json)); it does not change this verdict.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `gate` and `heldout` are two fixed sets of cases chosen before the run, and both are judged by the same rule. Only `gate` may choose the default profile. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `feat_x4_pcc`, `feat_x8_pcc`, `feat_x16_pcc`, `feat_x32_pcc`, `volume_pcc`, `logits_pcc`, `init_disp_pcc`, `disp_q_it1_pcc`, `disp_q_it4_pcc`, `disp_q_it8_pcc`, `disp_pcc`; relative_error: `disp_nrmse`; agreement: `disp_1px_agreement`, `disp_3px_agreement`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `96a41cc`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.tt-med.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

In that run `accurate`, with the settings that `fast` has now, misses one row: the held-out full-resolution disparity PCC. A later diagnosis traced it to bf16 precision in the front, which today's `accurate` changes. The verdict stays FAIL.

## `accurate` profile

27 PASS, 1 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | feat_x4_pcc | 0.998456 | 0.001544 | 0.001357 | 0.002045 | PASS |  |
| gate | feat_x8_pcc | 0.998119 | 0.001881 | 0.001698 | 0.002557 | PASS |  |
| gate | feat_x16_pcc | 0.998409 | 0.001591 | 0.001441 | 0.002171 | PASS |  |
| gate | feat_x32_pcc | 0.99872 | 0.00128 | 0.001156 | 0.001744 | PASS |  |
| gate | volume_pcc | 0.998857 | 0.001143 | 0.00101 | 0.001525 | PASS |  |
| gate | logits_pcc | 0.998986 | 0.001014 | 0.0009371 | 0.001416 | PASS |  |
| gate | init_disp_pcc | 0.99984 | 0.0001601 | 0.000119 | 0.0001884 | PASS |  |
| gate | disp_q_it1_pcc | 0.999803 | 0.0001974 | 0.0001534 | 0.0002401 | PASS |  |
| gate | disp_q_it4_pcc | 0.999885 | 0.0001148 | 0.0001207 | 0.0001911 | PASS |  |
| gate | disp_q_it8_pcc | 0.999807 | 0.0001933 | 0.0002246 | 0.0003468 | PASS |  |
| gate | disp_pcc | 0.999804 | 0.0001964 | 0.0002182 | 0.0003373 | PASS |  |
| gate | disp_nrmse | 0.0199944 | 0.01999 | 0.02109 | 0.03364 | PASS |  |
| gate | disp_1px_agreement | 0.9868 | 0.0132 | 0.01474 | 0.02311 | PASS |  |
| gate | disp_3px_agreement | 0.999942 | 5.836e-05 | 0.0004653 | 0.001698 | PASS |  |
| heldout | feat_x4_pcc | 0.998252 | 0.001748 | 0.001531 | 0.002306 | PASS |  |
| heldout | feat_x8_pcc | 0.997765 | 0.002235 | 0.00197 | 0.002965 | PASS |  |
| heldout | feat_x16_pcc | 0.998271 | 0.001729 | 0.001519 | 0.002289 | PASS |  |
| heldout | feat_x32_pcc | 0.998552 | 0.001448 | 0.001232 | 0.001858 | PASS |  |
| heldout | volume_pcc | 0.998657 | 0.001343 | 0.001177 | 0.001775 | PASS |  |
| heldout | logits_pcc | 0.999124 | 0.0008759 | 0.0008158 | 0.001234 | PASS |  |
| heldout | init_disp_pcc | 0.999967 | 3.323e-05 | 5.343e-05 | 9.015e-05 | PASS |  |
| heldout | disp_q_it1_pcc | 0.999939 | 6.122e-05 | 7.767e-05 | 0.0001265 | PASS |  |
| heldout | disp_q_it4_pcc | 0.999923 | 7.712e-05 | 7.179e-05 | 0.0001177 | PASS |  |
| heldout | disp_q_it8_pcc | 0.999879 | 0.0001205 | 9.112e-05 | 0.0001467 | PASS |  |
| heldout | disp_pcc | 0.999876 | 0.0001241 | 6.485e-05 | 0.0001073 | FAIL | outside the bf16 envelope |
| heldout | disp_nrmse | 0.0157627 | 0.01576 | 0.01143 | 0.01915 | PASS |  |
| heldout | disp_1px_agreement | 0.998576 | 0.001424 | 0.001766 | 0.003648 | PASS |  |
| heldout | disp_3px_agreement | 0.999664 | 0.0003357 | 9.182e-05 | 0.001138 | PASS |  |

## `fast` profile

7 PASS, 21 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | feat_x4_pcc | 0.996674 | 0.003326 | 0.001357 | 0.002045 | FAIL | outside the bf16 envelope |
| gate | feat_x8_pcc | 0.994698 | 0.005302 | 0.001698 | 0.002557 | FAIL | outside the bf16 envelope |
| gate | feat_x16_pcc | 0.994884 | 0.005116 | 0.001441 | 0.002171 | FAIL | outside the bf16 envelope |
| gate | feat_x32_pcc | 0.995374 | 0.004626 | 0.001156 | 0.001744 | FAIL | outside the bf16 envelope |
| gate | volume_pcc | 0.997581 | 0.002419 | 0.00101 | 0.001525 | FAIL | outside the bf16 envelope |
| gate | logits_pcc | 0.997345 | 0.002655 | 0.0009371 | 0.001416 | FAIL | outside the bf16 envelope |
| gate | init_disp_pcc | 0.999141 | 0.0008586 | 0.000119 | 0.0001884 | FAIL | outside the bf16 envelope |
| gate | disp_q_it1_pcc | 0.999287 | 0.0007133 | 0.0001534 | 0.0002401 | FAIL | outside the bf16 envelope |
| gate | disp_q_it4_pcc | 0.999504 | 0.0004961 | 0.0001207 | 0.0001911 | FAIL | outside the bf16 envelope |
| gate | disp_q_it8_pcc | 0.999496 | 0.0005042 | 0.0002246 | 0.0003468 | FAIL | outside the bf16 envelope |
| gate | disp_pcc | 0.999517 | 0.0004831 | 0.0002182 | 0.0003373 | FAIL | outside the bf16 envelope |
| gate | disp_nrmse | 0.0313527 | 0.03135 | 0.02109 | 0.03364 | PASS |  |
| gate | disp_1px_agreement | 0.979192 | 0.02081 | 0.01474 | 0.02311 | PASS |  |
| gate | disp_3px_agreement | 0.99986 | 0.0001395 | 0.0004653 | 0.001698 | PASS |  |
| heldout | feat_x4_pcc | 0.996567 | 0.003433 | 0.001531 | 0.002306 | FAIL | outside the bf16 envelope |
| heldout | feat_x8_pcc | 0.994636 | 0.005364 | 0.00197 | 0.002965 | FAIL | outside the bf16 envelope |
| heldout | feat_x16_pcc | 0.995052 | 0.004948 | 0.001519 | 0.002289 | FAIL | outside the bf16 envelope |
| heldout | feat_x32_pcc | 0.995163 | 0.004837 | 0.001232 | 0.001858 | FAIL | outside the bf16 envelope |
| heldout | volume_pcc | 0.997398 | 0.002602 | 0.001177 | 0.001775 | FAIL | outside the bf16 envelope |
| heldout | logits_pcc | 0.997935 | 0.002065 | 0.0008158 | 0.001234 | FAIL | outside the bf16 envelope |
| heldout | init_disp_pcc | 0.999934 | 6.563e-05 | 5.343e-05 | 9.015e-05 | PASS |  |
| heldout | disp_q_it1_pcc | 0.999887 | 0.0001128 | 7.767e-05 | 0.0001265 | PASS |  |
| heldout | disp_q_it4_pcc | 0.99984 | 0.0001599 | 7.179e-05 | 0.0001177 | FAIL | outside the bf16 envelope |
| heldout | disp_q_it8_pcc | 0.999817 | 0.0001828 | 9.112e-05 | 0.0001467 | FAIL | outside the bf16 envelope |
| heldout | disp_pcc | 0.999814 | 0.0001857 | 6.485e-05 | 0.0001073 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | disp_nrmse | 0.0193065 | 0.01931 | 0.01143 | 0.01915 | FAIL | outside the bf16 envelope |
| heldout | disp_1px_agreement | 0.997504 | 0.002496 | 0.001766 | 0.003648 | PASS |  |
| heldout | disp_3px_agreement | 0.999373 | 0.0006268 | 9.182e-05 | 0.001138 | PASS |  |

## Disclosures

- In the recorded run, `fast` differed from `accurate` only in math fidelity (HiFi2 against HiFi4 in the backbone and the cost filtering); both used bf16 weights. There is no separate envelope for `fast`, so its rows outside the bf16 envelope are FAILs.
- All three negative controls (left and right images swapped, the correlation shift off by one pixel, feature normalisation off) fail the full-resolution rows as required (`controls` in `results.json`).
- The rows were computed on ETH3D two-view training scenes. The ETH3D images, their ground truth, the per-scene crop windows and every error against the ETH3D ground truth are not in this release, because the ETH3D licence is not confirmed for redistribution. Only the agreement of the p150a with the fp32 reference ships.
- Two deviations from the pre-registration are disclosed in [GATES_DEVIATIONS.md](GATES_DEVIATIONS.md): the per-layer bf16 cast of the bf16 reference, and that the bounds were committed after two development passes of the v2 runner, whose device outputs the committed run reproduces bit for bit. Neither changes a verdict.
- The code changed after the run: two data-movement speed fixes. Their A/B record compares every device output and every verdict of the run before and after the fixes (`speed/speed_ab.json` and `speed/README.md` under `packaging/evidence/p150/wavefive-r7-9700x/`).
- The code changed again after the run: the fused geo-lookup kernel of the refinement loop, whose output differs slightly from that of the code before it. The whole check ran again on the kernel's code (`cleanroom-v2-fused-lookup/results.json` under `packaging/evidence/p150/wavefive-r7-9700x/`): every row keeps its verdict and every negative control still fails as required. The verdict above stays the first committed run's.
- The code changed a third time: three more kernels and a conv3d block setting. The whole check ran again on that code and gives the same rows as the run before it (`round2-2026-12-22/cleanroom-v2/results.json` under `packaging/evidence/p150/wavefive-r7-9700x/`). The verdict above stays the first committed run's.
- The code changed a fourth time: `fast` went to HiFi4 and became the default, and `accurate` got its split front. The check ran again on that code on 2026-12-27 (`quiet-2026-12-27/v2.score.log` under `packaging/evidence/p150/wavefive-r7-9700x/`): the verdict is FAIL there too, and the default `fast` fails `fast/heldout/disp_pcc`. The verdict above stays the first committed run's.
- `results.tt-med.json` holds the rows of `results.json` in the tt-med result schema, written by `code/scripts/tt_med_results.py`; nothing is re-scored, and a host test checks every row against `results.json`. The script also reads the run records `device_run.accurate.json` and `device_run.fast.json` and the date of a commit of the development history, none of which this repository ships, so it cannot be run again from a clone of this repository.

## Evidence

- [`cleanroom-v2/results.tt-med.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.tt-med.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.tt-med.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export FFS_CKPT=<model_best_bp2_serialize.pth> FFS_ETH3D=<ETH3D two-view training> FFS_TAO_ROOT=<tao-pytorch at e57dec31>
python code/scripts/make_refs.py              # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device    # both profiles on the p150a
python code/scripts/cleanroom_v2.py controls  # the negative controls
python code/scripts/cleanroom_v2.py score     # the verdicts, from the saved outputs
```

The inputs are the ETH3D two-view training scenes of the splits in `code/scripts/eth3d.py`, which `code/scripts/fetch_samples.sh` downloads from eth3d.net for users who accept the ETH3D terms. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.

- Replace each `<...>` in the block with your own path.
- `fetch_samples.sh` also needs the `py7zr` Python package (`pip install py7zr`), which this port does not install.
- `make_refs.py` needs a clean working tree. It writes the reference tensors to `eval/cache/v2/` (git-ignored) and overwrites `eval/v2/reference_manifest.v2.json` with your references, so compare with the committed copy (`git diff eval/v2/reference_manifest.v2.json`). It also writes `eval/v2/refs_meta.json` and `packaging/evidence/pc_cpu/refs_ground_truth.json`; the second holds errors against the ETH3D ground truth, so do not commit it.
- `cleanroom_v2.py score` overwrites `cleanroom-v2/results.json` in your clone with your own verdicts.
