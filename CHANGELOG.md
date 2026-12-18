# Changelog

All notable changes to fast-foundationstereo-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
- Accuracy check v2 results from the WAVEFIVE p150a: the pre-registered noise-envelope rule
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
