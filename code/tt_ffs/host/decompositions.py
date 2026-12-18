"""Exact reformulations of the ops TTNN 18b718f8 lacks, in torch, tested against torch's own op.

ConvTranspose3d with stride 2 (absent in TTNN): output index o = 2*i - p + k. Split by output parity a: every
output of parity a reads a 2-tap window of the input, so the layer is 8 plain conv3d (one per parity triple) with a
2 x 2 x 2 kernel over a padded input, then a pixel shuffle that interleaves the 8 results.
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F


def phase_taps_1d(k: int, p: int, op: int, n: int):
    """One axis of a stride-2 transposed conv over input length n. Output o = 2m + a reads input m + r with kernel
    index a + p - 2r. Returns the zero padding (left, right) of the input and per parity a its window start in the
    padded input and the kernel index read at each of its 2 window taps (None: a zero tap)."""
    out_len = (n - 1) * 2 - 2 * p + k + op
    assert out_len == 2 * n, f"k={k} p={p} op={op} gives {out_len}, not 2n"
    rel = {a: [r for r in range(-k, k + 1) if 0 <= a + p - 2 * r < k] for a in (0, 1)}
    assert all(max(r) - min(r) <= 1 for r in rel.values()), f"k={k} p={p}: a parity needs more than 2 taps"
    left = max(0, -min(min(r) for r in rel.values()))
    right = max(0, max(max(r) for r in rel.values()))
    phases = {}
    for a in (0, 1):
        r0 = min(rel[a])
        kk = [a + p - 2 * (r0 + t) for t in (0, 1)]
        phases[a] = (r0 + left, [x if 0 <= x < k else None for x in kk])
    return (left, right), phases


def phase_weights(w: torch.Tensor, p: int, op: int, n: tuple[int, int, int]):
    """ConvTranspose3d weight [Cin, Cout, k, k, k] (stride 2) -> (pads per axis, {parity triple: (window start per
    axis, conv3d weight [Cout, Cin, 2, 2, 2])})."""
    k = w.shape[2]
    axes = [phase_taps_1d(k, p, op, ni) for ni in n]
    out = {}
    for a in itertools.product((0, 1), repeat=3):
        sub = w.new_zeros(w.shape[1], w.shape[0], 2, 2, 2)
        for t in itertools.product((0, 1), repeat=3):
            idx = [axes[ax][1][a[ax]][1][t[ax]] for ax in range(3)]
            if None not in idx:
                sub[:, :, t[0], t[1], t[2]] = w[:, :, idx[0], idx[1], idx[2]].t()
        out[a] = (tuple(axes[ax][1][a[ax]][0] for ax in range(3)), sub)
    return [ax[0] for ax in axes], out


def deconv3d_by_phases(x: torch.Tensor, w: torch.Tensor, b, p: int, op: int) -> torch.Tensor:
    """torch NCDHW ConvTranspose3d(stride 2, padding p, output_padding op) as 8 conv3d and a pixel shuffle."""
    N, C, D, H, W = x.shape
    pads, subs = phase_weights(w, p, op, (D, H, W))
    xp = F.pad(x, (pads[2][0], pads[2][1], pads[1][0], pads[1][1], pads[0][0], pads[0][1]))
    ys = []
    for a in itertools.product((0, 1), repeat=3):
        (sd, sh, sw), sub = subs[a]
        ys.append(F.conv3d(xp[:, :, sd:sd + D + 1, sh:sh + H + 1, sw:sw + W + 1], sub))
    y = torch.stack(ys, dim=1).reshape(N, 2, 2, 2, -1, D, H, W)          # [N, ad, ah, aw, C, D, H, W]
    y = y.permute(0, 4, 5, 1, 6, 2, 7, 3).reshape(N, -1, 2 * D, 2 * H, 2 * W)
    return y if b is None else y + b.view(1, -1, 1, 1, 1)


def interp_matrix(n_in: int, scale: int) -> torch.Tensor:
    """[n_in * scale, n_in]: linear interpolation along one axis, align_corners=False, as F.interpolate."""
    n_out = n_in * scale
    src = ((torch.arange(n_out, dtype=torch.float64) + 0.5) / scale - 0.5).clamp(min=0)
    i0 = src.floor().long().clamp(max=n_in - 1)
    i1 = (i0 + 1).clamp(max=n_in - 1)
    lam = src - i0.double()
    m = torch.zeros(n_out, n_in, dtype=torch.float64)
    m[torch.arange(n_out), i0] += 1 - lam
    m[torch.arange(n_out), i1] += lam
    return m.float()


def trilinear_by_matrices(x: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """[B, D, H, W, C] trilinear upsampling (align_corners=False) as three axis matmuls."""
    B, D, H, W, C = x.shape
    md, mh, mw = (interp_matrix(n, scale).to(x.dtype) for n in (D, H, W))
    y = torch.einsum("pd,bdhwc->bphwc", md, x)
    y = torch.einsum("qh,bphwc->bpqwc", mh, y)
    return torch.einsum("rw,bpqwc->bpqrc", mw, y)
