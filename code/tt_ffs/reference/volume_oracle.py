"""The fused cost-volume kernel's math on the host, the oracle its tests compare with.

Per pixel, with l, r the (group-normalised) C features and pl, pr the P projections, all fp32, and 32-column blocks
for the projections: Lx = [l | 1 | pl] and Rx = [r | pr | 1], each C + 64 columns (pl, pr zero padded to 32). For
disparity d the right row is taken from pixel x - d, or the pad row [0 | 0 | 1] where x - d < 0, and
(Lx * Rx_d) @ Gx is the volume row [gwc (groups) | pl (P) | pr shifted (P)]: Gx sums each group's C / groups channels
into one column and copies the projection columns, whose products 1 * pr and pl * 1 are exact.
"""
import torch
import torch.nn.functional as F


def gx_matrix(C, groups, P):
    """[C + 64, groups + 2P] 0/1: column g sums channels g * C/groups .. (g + 1) * C/groups - 1, row C + j copies
    pr_j to column groups + P + j and row C + 32 + j copies pl_j to column groups + j."""
    g = torch.zeros(C + 64, groups + 2 * P)
    for c in range(C):
        g[c, c // (C // groups)] = 1.0
    for j in range(P):
        g[C + j, groups + P + j] = 1.0
        g[C + 32 + j, groups + j] = 1.0
    return g


def rows(l, r, pl, pr):
    """[N, C] features and [N, P] projections (fp32) -> Lx, Rx, each [N, C + 64]."""
    N, C = l.shape
    P = pl.shape[1]
    lx, rx = torch.zeros(N, C + 64), torch.zeros(N, C + 64)
    lx[:, :C], lx[:, C:C + 32], lx[:, C + 32:C + 32 + P] = l, 1.0, pl
    rx[:, :C], rx[:, C:C + P], rx[:, C + 32:] = r, pr, 1.0
    return lx, rx


def pad_row(C):
    row = torch.zeros(C + 64)
    row[C + 32:] = 1.0
    return row


def unit(t, groups):
    N, C = t.shape
    return F.normalize(t.reshape(N, groups, C // groups), dim=-1).reshape(N, C)


def volume(fl, fr, pl, pr, maxdisp, groups, normalize=True):
    """[1, H, W, C] features and [1, H, W, P] projections -> [1, maxdisp, H, W, groups + 2P] fp32 through the
    kernel's Lx, Rx, Gx formulation."""
    _, H, W, C = fl.shape
    P = pl.shape[-1]
    l, r = fl.float().reshape(-1, C), fr.float().reshape(-1, C)
    if normalize:
        l, r = unit(l, groups), unit(r, groups)
    lx, rx = rows(l, r, pl.float().reshape(-1, P), pr.float().reshape(-1, P))
    rxp = torch.cat([pad_row(C).expand(H, maxdisp, -1), rx.reshape(H, W, -1)], 1)
    G = gx_matrix(C, groups, P)
    out = torch.empty(1, maxdisp, H, W, groups + 2 * P)
    for d in range(maxdisp):
        rs = rxp[:, maxdisp - d:maxdisp - d + W].reshape(H * W, -1)
        out[0, d] = ((lx * rs) @ G).reshape(H, W, -1)
    return out
