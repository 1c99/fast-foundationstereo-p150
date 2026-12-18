"""Gate metrics of the port (docs/GATES_PREREG.md section 3). Every metric compares a split's outputs, stacked over
its scenes, with the same stack of ref_fp32."""

from __future__ import annotations

import numpy as np
import torch

S5_ROWS = ("disp_pcc", "disp_nrmse", "disp_1px_agreement", "disp_3px_agreement")
STAGE_ROWS = {"feat_x4": "feat_x4_pcc", "feat_x8": "feat_x8_pcc", "feat_x16": "feat_x16_pcc",
              "feat_x32": "feat_x32_pcc", "volume": "volume_pcc", "logits": "logits_pcc",
              "init_disp": "init_disp_pcc", "disp_q_it1": "disp_q_it1_pcc", "disp_q_it4": "disp_q_it4_pcc",
              "disp_q_it8": "disp_q_it8_pcc"}


def to_ref_layout(stage: str, t: torch.Tensor) -> torch.Tensor:
    """A channels-last tap of the port in the reference's layout: volumes NCDHW (logits without C), images NCHW,
    the full-resolution disparity N1HW."""
    t = t.float()
    if t.dim() == 5:
        t = t.permute(0, 4, 1, 2, 3)
        return t[:, 0] if stage == "logits" else t
    if t.dim() == 4:
        return t.permute(0, 3, 1, 2).contiguous()
    return t.unsqueeze(1)


def _f64(t) -> np.ndarray:
    return (t.detach().double().cpu().numpy() if torch.is_tensor(t) else np.asarray(t, np.float64)).reshape(-1)


def pcc(x, ref) -> float:
    a, b = _f64(x), _f64(ref)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def valid_mask(windows: list[tuple[int, int]], shape: tuple[int, ...]) -> torch.Tensor:
    """(N, 1, H, W) bool: the pixels of each fitted frame that came from its image (not replicate padding)."""
    m = torch.zeros(shape, dtype=torch.bool)
    for i, (h, w) in enumerate(windows):
        m[i, :, :h, :w] = True
    return m


def disparity_rows(disp: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """The S5 rows over the valid pixels of every scene of a split."""
    x, r = disp[valid].double(), ref[valid].double()
    err = (x - r).abs()
    return {"disp_pcc": pcc(x, r),
            "disp_nrmse": float(torch.sqrt(((x - r) ** 2).mean()) / r.std()),
            "disp_1px_agreement": float((err <= 1.0).double().mean()),
            "disp_3px_agreement": float((err <= 3.0).double().mean())}


def ground_truth_rows(disp: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Errors against ground truth on the non-occluded pixels with a known disparity (not a v2 gate)."""
    e = np.abs(disp[mask].astype(np.float64) - gt[mask].astype(np.float64))
    g = np.abs(gt[mask].astype(np.float64))
    return {"epe_px": float(e.mean()), "bad1": float((e > 1).mean()), "bad2": float((e > 2).mean()),
            "d1": float(((e > 3) & (e > 0.05 * g)).mean()), "pixels": int(mask.sum())}
