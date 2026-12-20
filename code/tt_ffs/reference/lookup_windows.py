"""The fused geo-lookup kernel's math on the host, the oracle its tests compare with.

The sources are in the one-page-per-pixel layout the kernel reads: volume level l is [N, L_l * 32] (stick j of a row
is the 32 channels at disparity position j) and correlation level l is [N, (W_l + 10) * 32] (TTOps.geo_init's
shifted-channel image, img[p, c] = corr_l(p - 5 + c - 4)). The output is [N, 640] in output-tile order: per level the
9 volume taps tap-major over 32 channels, then 32 correlation columns (taps 0..8, then 23 zeros).
"""
import torch

RADIUS, GWIN, CWIN, PAD = 4, 10, 2, 5


def positions(d, W, level):
    """fp32, in the reader's operation order. d: [N] fp32 -> (i0, f, j0, g), each [N]; i0, j0 int64."""
    d = d.float()
    s = 0.5 ** level
    w = (torch.arange(d.numel()) % W).float()
    x = d * s
    fx = torch.floor(x)
    y = (w * s + PAD) - x
    fy = torch.floor(y)
    return fx.long() - RADIUS, x - fx, fy.long(), y - fy


def windows(page, start, count):
    """page [N, P * 32] -> [N, count * 32]: sticks start .. start + count - 1, 0 where a stick is outside [0, P)."""
    N = page.shape[0]
    P = page.shape[1] // 32
    idx = start[:, None] + torch.arange(count)
    ok = (idx >= 0) & (idx < P)
    g = page.view(N, P, 32)[torch.arange(N)[:, None], idx.clamp(0, P - 1)].clone()
    g[~ok] = 0
    return g.reshape(N, count * 32)


def stage(sources, d, W, levels=2):
    """[N, 768] in the source dtype: per level the volume window (10 sticks), then per level the correlation window
    (2 sticks). This is what the reader writes to the staging CBs, one row per pixel."""
    vol, corr = [], []
    for lvl in range(levels):
        i0, _, j0, _ = positions(d, W, lvl)
        vol.append(windows(sources[lvl], i0, GWIN))
        corr.append(windows(sources[levels + lvl], j0, CWIN))
    return torch.cat(vol + corr, dim=1)


def fracs(d, W, levels=2):
    """[N, 2 * levels] fp32: f0, g0, f1, g1, the reader's frac-tile columns."""
    out = []
    for lvl in range(levels):
        _, f, _, g = positions(d, W, lvl)
        out += [f, g]
    return torch.stack(out, dim=1)


def lookup(sources, d, W, levels=2):
    """sources = [vol0, vol1, corr0, corr1] -> [N, 640] fp32 in output-tile order."""
    N = d.numel()
    out = []
    for lvl in range(levels):
        i0, f, j0, g = positions(d, W, lvl)
        T = windows(sources[lvl], i0, GWIN).float().view(N, GWIN, 32)
        out += [T[:, k] + f[:, None] * (T[:, k + 1] - T[:, k]) for k in range(2 * RADIUS + 1)]
        C = windows(sources[levels + lvl], j0, CWIN).float().view(N, CWIN, 32)
        c = C[:, 0] + g[:, None] * (C[:, 1] - C[:, 0])
        c[:, 2 * RADIUS + 1:] = 0
        out.append(c)
    return torch.cat(out, dim=1)

