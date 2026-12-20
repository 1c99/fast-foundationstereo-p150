**Research use only. Not a medical device. Not for diagnosis or treatment.**

# C-Fast-FoundationStereo on Tenstorrent p150a

NVIDIA's C-Fast-FoundationStereo stereo disparity network running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/fast-foundationstereo-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/fast-foundationstereo-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Takes a rectified stereo pair (left and right image of the same size) and returns the disparity of the left view in pixels, and depth when the focal length and baseline are given.
- Runs at 480 x 640 with a 192-pixel maximum disparity and 8 refinement iterations, the settings of NVIDIA TAO's production spec for this checkpoint. A larger pair is centre-cropped, a smaller one edge-padded.
- Runs the TTNN port on the p150a (`tt`, the whole forward as one metal trace) or the fp32 reference on any CPU (`cpu_fp32`), in two precision profiles: `accurate` (HiFi4, the default) and `fast` (HiFi2 in the backbone and cost filtering).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Traced forward on the device, 480 x 640 pair, 8 iterations (p50, N=20) | 181.8 | 183.0 | ms |
| Same, before the fused geo-lookup kernel of 2026-12-19 (A/B, median of 5 runs of N=20) | 240.9 | 242.1 | ms |
| Python `predict`: crop and normalise, upload, trace replay, read-back (p50, N=20) | 198.5 | 200.5 | ms |
| Served `POST /predict` of the synthetic pair, request total (N=1) | 252 | 257 | ms |

Source: [`bench.json`](packaging/evidence/p150/wavefive-r7-9700x/bench.json), [`kernel/speed_ab.json`](packaging/evidence/p150/wavefive-r7-9700x/kernel/speed_ab.json), [`smoke.tt.accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.accurate.json), [`smoke.tt.fast.json`](packaging/evidence/p150/wavefive-r7-9700x/smoke.tt.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/fast-foundationstereo-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/fast-foundationstereo-p150
cd fast-foundationstereo-p150
pip install -e ".[server]"
```

**Run.**

```python
import numpy as np
from PIL import Image
from tt_ffs.api import FastFoundationStereo
from tt_ffs.samples import DIR

left, right = (np.asarray(Image.open(DIR / f"synthetic_{s}.png").convert("RGB")) for s in ("left", "right"))
m = FastFoundationStereo.from_pretrained(backend="cpu_fp32")   # backend="tt" on a p150a
print(m.predict(left, right).disparity.shape)   # (H, W) disparity of the left view, in pixels
```

**Serve.**

```bash
FFS_BACKEND=tt FFS_PROFILE=accurate python -m uvicorn --port 20000 tt_ffs.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 28 | 27 | 1 | 0 | 0 | 0 |
| `fast` | 28 | 7 | 21 | 0 | 0 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-15 on the WAVEFIVE p150a, code at `96a41cc`. This committed run is the verdict and is not re-scored. Two earlier development passes of the same runner are disclosed in `docs/GATES_DEVIATIONS.md`.

Rows that did not pass:

- `accurate`, heldout, disp_pcc: device vs fp32 0.999876, d_device 0.0001241 > bound 0.0001073 (e_ref 6.485e-05): **FAIL**, outside the bf16 envelope.
- `fast`, gate, feat_x4_pcc: device vs fp32 0.996674, d_device 0.003326 > bound 0.002045 (e_ref 0.001357): **FAIL**, outside the bf16 envelope.
- `fast`, gate, feat_x8_pcc: device vs fp32 0.994698, d_device 0.005302 > bound 0.002557 (e_ref 0.001698): **FAIL**, outside the bf16 envelope.
- `fast`, gate, feat_x16_pcc: device vs fp32 0.994884, d_device 0.005116 > bound 0.002171 (e_ref 0.001441): **FAIL**, outside the bf16 envelope.
- `fast`, gate, feat_x32_pcc: device vs fp32 0.995374, d_device 0.004626 > bound 0.001744 (e_ref 0.001156): **FAIL**, outside the bf16 envelope.
- `fast`, gate, volume_pcc: device vs fp32 0.997581, d_device 0.002419 > bound 0.001525 (e_ref 0.00101): **FAIL**, outside the bf16 envelope.
- `fast`, gate, logits_pcc: device vs fp32 0.997345, d_device 0.002655 > bound 0.001416 (e_ref 0.0009371): **FAIL**, outside the bf16 envelope.
- `fast`, gate, init_disp_pcc: device vs fp32 0.999141, d_device 0.0008586 > bound 0.0001884 (e_ref 0.000119): **FAIL**, outside the bf16 envelope.
- `fast`, gate, disp_q_it1_pcc: device vs fp32 0.999287, d_device 0.0007133 > bound 0.0002401 (e_ref 0.0001534): **FAIL**, outside the bf16 envelope.
- `fast`, gate, disp_q_it4_pcc: device vs fp32 0.999504, d_device 0.0004961 > bound 0.0001911 (e_ref 0.0001207): **FAIL**, outside the bf16 envelope.
- `fast`, gate, disp_q_it8_pcc: device vs fp32 0.999496, d_device 0.0005042 > bound 0.0003468 (e_ref 0.0002246): **FAIL**, outside the bf16 envelope.
- `fast`, gate, disp_pcc: device vs fp32 0.999517, d_device 0.0004831 > bound 0.0003373 (e_ref 0.0002182): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, feat_x4_pcc: device vs fp32 0.996567, d_device 0.003433 > bound 0.002306 (e_ref 0.001531): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, feat_x8_pcc: device vs fp32 0.994636, d_device 0.005364 > bound 0.002965 (e_ref 0.00197): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, feat_x16_pcc: device vs fp32 0.995052, d_device 0.004948 > bound 0.002289 (e_ref 0.001519): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, feat_x32_pcc: device vs fp32 0.995163, d_device 0.004837 > bound 0.001858 (e_ref 0.001232): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, volume_pcc: device vs fp32 0.997398, d_device 0.002602 > bound 0.001775 (e_ref 0.001177): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, logits_pcc: device vs fp32 0.997935, d_device 0.002065 > bound 0.001234 (e_ref 0.0008158): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, disp_q_it4_pcc: device vs fp32 0.99984, d_device 0.0001599 > bound 0.0001177 (e_ref 7.179e-05): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, disp_q_it8_pcc: device vs fp32 0.999817, d_device 0.0001828 > bound 0.0001467 (e_ref 9.112e-05): **FAIL**, outside the bf16 envelope.
- `fast`, heldout, disp_pcc: device vs fp32 0.999814, d_device 0.0001857 > bound 0.0001073 (e_ref 6.485e-05): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, disp_nrmse: device vs fp32 0.0193065, d_device 0.01931 > bound 0.01915 (e_ref 0.01143): **FAIL**, outside the bf16 envelope.

`accurate` misses one row: the held-out full-resolution disparity PCC. The other held-out rows of the same output (NRMSE, 1 px and 3 px agreement) pass. The cause is not established, and the verdict stays FAIL.

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `96a41cc`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.tt-med.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.tt-med.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.tt-med.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Not for driving, navigation or any other safety-relevant use.
- Fixed input size: 480 x 640, 192-pixel maximum disparity, 8 iterations. Pixels outside the centred window are lost, and disparities above 192 px cannot be represented. Batch 1, one pair per request, one chip.
- Accuracy was measured as agreement with the same model in fp32 on a CPU, on 18 ETH3D two-view training scenes. It says nothing about other domains (endoscopy, driving, aerial), and it is not a benchmark of the model.
- Two deviations from the gate pre-registration are disclosed in [docs/GATES_DEVIATIONS.md](https://github.com/1c99/fast-foundationstereo-p150/blob/main/docs/GATES_DEVIATIONS.md). Neither changes a verdict.
- Worker dispatch on an 11 x 10 grid only; ETH dispatch has not run with the pinned tt-metal.

## Citation

Cite the upstream release: NVIDIA, [C-Fast-FoundationStereo](https://huggingface.co/nvidia/c-fast-foundationstereo)
(model card and checkpoint). The reference named on the model card:
[Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching](https://arxiv.org/abs/2512.11130).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  `model_best_bp2_serialize.pth` of
  [nvidia/c-fast-foundationstereo](https://huggingface.co/nvidia/c-fast-foundationstereo) at commit
  `c71bfc0e017e140d41453d7da632cd5dd6208171` from Hugging Face the first time it runs, and checks its sha256 before
  loading it.
- **Upstream terms.** C-Fast-FoundationStereo is released under the
  [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)
  ([model card](https://huggingface.co/nvidia/c-fast-foundationstereo)). Your use of the weights is governed by those
  terms.
- **Download.** Log in with your own Hugging Face account, accept any terms shown on the model page, then download:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download nvidia/c-fast-foundationstereo model_best_bp2_serialize.pth --revision c71bfc0e017e140d41453d7da632cd5dd6208171
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample pair is synthetic, Apache-2.0 (`code/tt_ffs/samples/README.md`). The accuracy check ran on
  ETH3D scenes, whose images, ground truth and ground-truth errors are not in this repository. See [NOTICE](NOTICE).
- **Credit.** Evaluated on scenes from the ETH3D stereo benchmark (https://www.eth3d.net/), CC BY-NC-SA; no ETH3D images are redistributed.
