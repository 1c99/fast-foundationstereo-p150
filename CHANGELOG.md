# Changelog

All notable changes to fast-foundationstereo-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-27

**Accuracy check v2 on record: FAIL** (2026-12-15, with the settings of that date: `accurate` 27 of 28 rows PASS,
`fast` 7 of 28; code `96a41cc` of the development history;
[results](https://github.com/1c99/fast-foundationstereo-p150/blob/v0.4.0/packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.tt-med.json)).

**The default profile is now `fast` (HiFi4), and it fails one v2 row**: `fast/heldout/disp_pcc`, device 0.99987884
against bf16 CPU 0.99993515, bound 1.0727e-4 on the distance from 1 (run of 2026-12-27, whose verdict is FAIL as well;
[score
log](https://github.com/1c99/fast-foundationstereo-p150/blob/v0.4.0/packaging/evidence/p150/wavefive-r7-9700x/quiet-2026-12-27/v2.score.log)).

> **Upgrading from 0.3.0: `FFS_PROFILE=accurate` is now slower.** A script that sets it (or passes
> `profile="accurate"`) gets the new split-precision profile after this update. Use `FFS_PROFILE=fast` for the old
> speed. The new `accurate` profile is more precise and about 2.5 times slower (331.85 ms against 135.31 ms device
> time, test PC, quiet run 2026-12-27).

### Added

- A new `accurate` profile: split precision in the front (backbone, cost volume, cost filtering, classifier), with
  fp32 activations and each conv and matmul on the bf16 halves of activations and weights (`code/tt_ffs/tt/split.py`).
  Traced forward 331.85 ms on the test PC's p150a, against 135.31 ms for `fast` (2026-12-27).
- A pre-registered check of the HiFi4 `fast` on 14 ETH3D two-view test scenes not used before: all 28 rows PASS
  (`packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26/results.json`). It does not change the
  record. Known limit of `fast`: on one held-out scene of the fresh check's second split it still shows a local
  disparity error; that split passes only because the bf16 CPU reference is itself far from fp32 there, which widens
  the bound.
- The run of 2026-12-27 on this code (`packaging/evidence/p150/wavefive-r7-9700x/quiet-2026-12-27/`): v2 verdict FAIL;
  `accurate` 28 of 28 rows PASS, `fast` 27 of 28, failing `fast/heldout/disp_pcc`.

### Changed

- The default profile is now `fast`, at HiFi4: the settings that 0.3.0 called `accurate`, so the default's precision
  and speed are those of 0.3.0's default. The HiFi2 setting that 0.3.0 called `fast` is gone.
- Docs wording: the machine the numbers were measured on is called "the test PC".

### Fixed

- README download steps: the upstream weights repository is not gated, so no Hugging Face login is needed, and the
  `huggingface_hub` install line no longer names the `cli` extra.
- NOTICE carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- `docs/ACCURACY.md`: the reproduce steps name the `py7zr` requirement and the committed files they overwrite, and say
  that `code/scripts/tt_med_results.py` cannot be run again from this repository. No number or verdict changes.

## [0.3.0] - 2026-12-22

### Added

- Device and host tests of the three new kernels (`test_volume_kernel_{host,device}.py`, `test_rm_eltwise_device.py`,
  `test_phase_shuffle_device.py`) and their timing scripts (`code/scripts/time_volume_kernel.py`,
  `code/scripts/time_rm_eltwise.py`).
- `code/scripts/dump_taps.py`, which saves every stage output of the device so two versions of the code can be
  compared bit for bit.

### Changed

- The cost volume, the elementwise ops between the conv3d layers and the pixel shuffle of the transposed conv3d are
  three custom `ttnn.generic_op` kernels (`code/tt_ffs/tt/{volume_kernel,rm_eltwise,phase_shuffle}.py`), and the
  full-resolution conv3d layers use 8x8x16 output blocks. Traced forward 183.0 -> 135.2 ms (`accurate`) and 181.8 ->
  134.2 ms (`fast`) in an alternating A/B on the test PC's p150a
  (`packaging/evidence/p150/wavefive-r7-9700x/round2-2026-12-22/`).
- The output does not change: every stage tap of two gate scenes is bit-identical to 0.2.0 in both profiles, and the
  accuracy check v2, run again on this code, gives the same 68 rows. The port verdict stays FAIL and every negative
  control still fails as required. The published verdict stays the first committed run (`cleanroom-v2/`).
- The README speed table, the model card and `docs/PERFORMANCE.md` read new measurements of this code (`bench.json`,
  `round2-2026-12-22/ab_rr.json`), and the served smoke tests ran again on it.

## [0.2.0] - 2026-12-20

### Added

- `code/tt_ffs/reference/lookup_windows.py`, the fused geo-lookup kernel's math on the host, with host tests against
  `TorchOps.geo_lookup`; `test_lookup_kernel_device.py` checks the kernel against it on captured scenes
  (`code/scripts/capture_geo_sources.py` writes them), and `code/scripts/time_lookup_kernel.py` times the kernel
  alone.
- `code/scripts/profile_ops.py` also sums the device op profile by model stage.

### Changed

- The refinement loop's geometry and correlation lookup is one custom `ttnn.generic_op`
  (`code/tt_ffs/tt/lookup_kernel.py`, kernels `code/tt_ffs/tt/kernels/lookup_{reader,compute,writer}.cpp`) instead of
  four `grid_sample` calls and 19 glue ops per iteration, and `geo_init` lays its sources out one page per pixel.
  Traced forward 242.1 -> 183.0 ms (`accurate`) and 240.9 -> 181.8 ms (`fast`) in an alternating A/B on the test PC's
  p150a (`packaging/evidence/p150/wavefive-r7-9700x/kernel/`).
- The output is not bit-identical to the previous code, so the whole accuracy check v2 ran again on this code
  (`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2-fused-lookup/results.json`): every one of the 68 rows keeps
  its verdict, the port verdict stays FAIL and every negative control still fails as required. The frozen end-to-end
  gates hold and the traced output equals the untraced one. The published verdict stays the first committed run
  (`cleanroom-v2/`).
- The README speed table, the model card and `docs/PERFORMANCE.md` read the kernel's measurements (`bench.json`,
  `kernel/speed_ab.json`, `kernel/kernel_time.json`) and the served smoke tests run on this code.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

## [0.1.2] - 2026-12-18

### Added

- Credit for the evaluation data, in the README, NOTICE, LICENSES.md and the model card: "Evaluated on scenes from the
  ETH3D stereo benchmark (https://www.eth3d.net/), CC BY-NC-SA; no ETH3D images are redistributed."

### Fixed

- README and model card limitations: `docs/GATES_DEVIATIONS.md`, which the Hugging Face package does not ship, is now
  a GitHub URL.

## [0.1.1] - 2026-12-18

### Fixed

- The served container could not load the checkpoint: it pickles three timm classes, and the image has no timm
  (`ModuleNotFoundError: No module named 'timm'` at boot). timm joins the modules whose classes the loader stubs
  (`code/tt_ffs/weights.py`); the loaded tensors are identical to a load through timm, so no result changes. A host
  test loads each foreign class of the checkpoint with its package absent.

## [0.1.0] - 2026-12-18

### Added

- First public release of C-Fast-FoundationStereo on Tenstorrent p150a: the `bp2` checkpoint of
  `nvidia/c-fast-foundationstereo` with every stage in TTNN, the forward captured as one metal trace, the `accurate`
  and `fast` profiles, an fp32 CPU backend, a FastAPI server and a synthetic sample pair.
- Accuracy check v2 results from the test PC's p150a: the pre-registered noise-envelope rule
  (`docs/GATES_PREREG.md`) against NVIDIA TAO fp32 and bf16 CPU references, every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md). The port verdict is FAIL. The first complete run is the verdict and is not
  re-scored.
- `docs/GATES_DEVIATIONS.md` discloses two deviations from the pre-registration: the per-layer bf16 cast of the bf16
  reference, and that the bounds were committed after two development passes of the v2 runner, which the committed
  run reproduces bit for bit. Neither changes a verdict.
- `cleanroom-v2/results.tt-med.json`: the same rows in the tt-med result schema, written by
  `code/scripts/tt_med_results.py` from `results.json` (nothing re-scored), with a host test.

### Changed

- Speed, bit-exact: two data-movement fixes found with `code/scripts/profile_ops.py` (the trilinear x4 matmuls fold
  their batch axis into the rows; the lookup grids are untilized before their reshape) shorten the traced forward.
  Every v2 device output is bit-identical to the earlier code and every verdict is unchanged
  (`packaging/evidence/p150/wavefive-r7-9700x/speed/`).
