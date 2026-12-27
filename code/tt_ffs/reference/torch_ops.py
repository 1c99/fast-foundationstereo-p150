"""The fp32 CPU backend of `tt_ffs.model`: every op the network uses, on channels-last torch tensors.

Layouts: images [B, H, W, C]; volumes [B, D, H, W, C]; token rows [..., C]. Factories (`conv2d`, `conv3d`, ...)
take torch-layout weights and return the layer as a callable; the device backend (`tt_ffs.tt.ops`) has the same
names and signatures. The composite ops (`gwc_volume`, `geo_lookup`, ...) state the exact math the device
decompositions are tested against.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

ACTS = {
    None: lambda x: x,
    "relu": torch.relu,
    "leaky": lambda x: F.leaky_relu(x, 0.01),
    "gelu": F.gelu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
}


class TorchOps:
    name = "cpu_fp32"

    def __init__(self, dtype=torch.float32):
        self.dtype = dtype

    # ---- host boundary
    def upload(self, x: torch.Tensor):
        return x.to(self.dtype)

    def download(self, x) -> torch.Tensor:
        return x.float()

    def begin(self, part: str):
        pass

    def sync(self):
        pass

    def attention_params(self, raw: dict) -> dict:
        """The disparity transformer layer's callables from its raw weights (see `disparity_attention`)."""
        lin = lambda n, act=None: self.linear(raw[f"{n}_w"], raw[f"{n}_b"], act)
        return {"q": lin("q"), "k": lin("k"), "v": lin("v"), "out": lin("out"), "fc1": lin("fc1", "gelu"),
                "fc2": lin("fc2"), "norm1": self.layernorm(raw["norm1_w"], raw["norm1_b"], 1e-5),
                "norm2": self.layernorm(raw["norm2_w"], raw["norm2_b"], 1e-5), "pos": raw["pos"]}

    def lookup_layout(self, C: int, K: int, levels: int) -> list[int]:
        """`geo_lookup` channels are in the canonical order here."""
        return list(range(levels * (C * K + K)))

    def shape(self, x):
        return tuple(x.shape)

    def cat_batch(self, xs):
        return torch.cat(xs, dim=0)

    def take_batch(self, x, i: int):
        return x[i:i + 1]

    def tokens(self, x):
        B, H, W, C = x.shape
        return x.reshape(B, H * W, C)

    def untokens(self, t, shape):
        return t.reshape(shape)

    def context_input(self, x):
        return x

    def add_const(self, x, c: torch.Tensor):
        return x + c.to(x.dtype)

    def to_fp32(self, x):
        return x.float()

    def add_fp32(self, a, b):
        return a.float() + b.float()

    # ---- layers
    def conv2d(self, w, b=None, stride=1, padding=0, groups=1, act=None):
        w = w.to(self.dtype)
        b = None if b is None else b.to(self.dtype)
        f = ACTS[act]

        def run(x):
            y = F.conv2d(x.permute(0, 3, 1, 2), w, b, stride, padding, 1, groups)
            return f(y).permute(0, 2, 3, 1).contiguous()
        return run

    def deconv2d(self, w, b=None, stride=2, padding=1, act=None):
        w = w.to(self.dtype)
        b = None if b is None else b.to(self.dtype)
        f = ACTS[act]

        def run(x):
            y = F.conv_transpose2d(x.permute(0, 3, 1, 2), w, b, stride, padding)
            return f(y).permute(0, 2, 3, 1).contiguous()
        return run

    def conv3d(self, w, b=None, stride=1, padding=0, act=None):
        w = w.to(self.dtype)
        b = None if b is None else b.to(self.dtype)
        f = ACTS[act]

        def run(x):
            y = F.conv3d(x.permute(0, 4, 1, 2, 3), w, b, stride, padding)
            return f(y).permute(0, 2, 3, 4, 1).contiguous()
        return run

    def deconv3d(self, w, b=None, stride=2, padding=1, output_padding=0, act=None):
        w = w.to(self.dtype)
        b = None if b is None else b.to(self.dtype)
        f = ACTS[act]

        def run(x):
            y = F.conv_transpose3d(x.permute(0, 4, 1, 2, 3), w, b, stride, padding, output_padding)
            return f(y).permute(0, 2, 3, 4, 1).contiguous()
        return run

    def linear(self, w, b=None, act=None):
        w = w.to(self.dtype)
        b = None if b is None else b.to(self.dtype)
        f = ACTS[act]
        return lambda x: f(F.linear(x, w, b))

    def layernorm(self, w, b, eps):
        w, b = w.to(self.dtype), b.to(self.dtype)
        return lambda x: F.layer_norm(x, (x.shape[-1],), w, b, eps)

    # ---- elementwise and reductions
    def act(self, x, kind):
        return ACTS[kind](x)

    def add(self, a, b, act=None):
        return ACTS[act](a + b)

    def sub(self, a, b):
        return a - b

    def mul(self, a, b):
        return a * b

    def scale(self, x, s: float):
        return x * s

    def rsub(self, x, s: float):
        return s - x

    def cat(self, xs):
        return torch.cat(xs, dim=-1)

    def split(self, x, sizes):
        return list(torch.split(x, sizes, dim=-1))

    def instance_norm(self, x, eps=1e-5, act=None):
        """[B, H, W, C], statistics per (B, C) over H, W, no affine."""
        mean = x.mean(dim=(1, 2), keepdim=True)
        var = x.var(dim=(1, 2), keepdim=True, unbiased=False)
        return ACTS[act]((x - mean) / torch.sqrt(var + eps))

    def channel_attention(self, x, fc1, fc2):
        """sigmoid(fc(avgpool) + fc(maxpool)) * x, the gate over channels of [B, H, W, C]."""
        avg = x.mean(dim=(1, 2), keepdim=True)
        mx = x.amax(dim=(1, 2), keepdim=True)
        gate = torch.sigmoid(fc2(fc1(avg)) + fc2(fc1(mx)))
        return gate * x

    def spatial_attention(self, x, conv7):
        """sigmoid(conv7([mean_c, max_c])) of [B, H, W, C] as [B, H, W, 1]."""
        return conv7(torch.cat([x.mean(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)], dim=-1))

    def broadcast_d(self, att, cv):
        """sigmoid(att) of [B, H, W, C] times every disparity plane of cv [B, D, H, W, C]."""
        return torch.sigmoid(att).unsqueeze(1) * cv

    # ---- backbone composites
    def xca(self, x, qkv, proj, temperature: torch.Tensor, heads: int):
        """Cross-covariance attention of tokens [B, N, C]: per head a (C/h x C/h) softmax over L2-normalised
        token-axis q and k, scaled by a learned temperature."""
        B, N, C = x.shape
        t = qkv(x).reshape(B, N, 3, heads, C // heads).permute(2, 0, 3, 4, 1)
        q, k, v = F.normalize(t[0], dim=-1), F.normalize(t[1], dim=-1), t[2]
        attn = torch.softmax(q @ k.transpose(-2, -1) * temperature.to(x.dtype), dim=-1)
        return proj((attn @ v).permute(0, 3, 1, 2).reshape(B, N, C))

    # ---- cost volumes
    def gwc_volume(self, fl, fr, maxdisp: int, groups: int, normalize: bool = True, shift: int = 0):
        """[B, H, W, C] pair to [B, D, H, W, groups]: vol[d, h, w, g] = <l[h, w, g], r[h, w - d - shift, g]> over the
        group's channels, zero where w - d - shift < 0. `shift` != 0 exists only for a negative control."""
        B, H, W, C = fl.shape
        l = fl.float().reshape(B, H, W, groups, C // groups)
        r = fr.float().reshape(B, H, W, groups, C // groups)
        if normalize:
            l, r = F.normalize(l, dim=-1), F.normalize(r, dim=-1)
        vol = l.new_zeros(B, maxdisp, H, W, groups)
        for d in range(maxdisp):
            s = d + shift
            if s == 0:
                vol[:, d] = (l * r).sum(-1)
            elif 0 < s < W:
                vol[:, d, :, s:] = (l[:, :, s:] * r[:, :, :-s]).sum(-1)
        return vol.to(fl.dtype)

    def cost_volume(self, fl, fr, pl, pr, maxdisp: int, groups: int, normalize: bool = True, shift: int = 0):
        """[gwc_volume | concat_volume] along channels; the concat part ignores `shift`."""
        return self.cat([self.gwc_volume(fl, fr, maxdisp, groups, normalize, shift), self.concat_volume(pl, pr, maxdisp)])

    def concat_volume(self, pl, pr, maxdisp: int):
        """[B, D, H, W, 2C]: the left projection at every d, the right one shifted by d with zeros where w < d."""
        B, H, W, C = pl.shape
        vol = pl.new_zeros(B, maxdisp, H, W, 2 * C)
        vol[..., :C] = pl.unsqueeze(1)
        for d in range(maxdisp):
            if d == 0:
                vol[:, d, ..., C:] = pr
            else:
                vol[:, d, :, d:, C:] = pr[:, :, :-d]
        return vol

    # ---- cost filtering composites
    def disparity_attention(self, cv, p: dict, heads: int):
        """One post-norm transformer layer over the D axis of cv [B, D, H, W, C] with a sinusoidal position code.
        The checkpoint's attention mixes the `heads` slices of each token with each other: q, k, v of one token are
        viewed as (heads x C/heads) and SDPA runs over the heads axis."""
        B, D, H, W, C = cv.shape
        x = cv.permute(0, 2, 3, 1, 4).reshape(B * H * W, D, C) + p["pos"][:D].to(cv.dtype)
        q = p["q"](x).reshape(-1, D, heads, C // heads)
        k = p["k"](x).reshape(-1, D, heads, C // heads)
        v = p["v"](x).reshape(-1, D, heads, C // heads)
        a = F.scaled_dot_product_attention(q, k, v).reshape(-1, D, C)
        x = p["norm1"](x + p["out"](a))
        x = p["norm2"](x + p["fc2"](p["fc1"](x)))
        return x.reshape(B, H, W, D, C).permute(0, 3, 1, 2, 4).contiguous()

    def trilinear_x4(self, x):
        """[B, D, H, W, C] -> [B, 4D, 4H, 4W, C], trilinear, align_corners=False."""
        y = F.interpolate(x.permute(0, 4, 1, 2, 3), scale_factor=4, mode="trilinear", align_corners=False)
        return y.permute(0, 2, 3, 4, 1).contiguous()

    def soft_argmin(self, logits):
        """logits [B, D, H, W, 1] -> (softmax over D [B, D, H, W], expected disparity [B, H, W, 1])."""
        x = logits[..., 0]
        prob = torch.softmax(x, dim=1)
        disp = (prob * torch.arange(x.shape[1], dtype=x.dtype).view(1, -1, 1, 1)).sum(1)
        return prob, disp.unsqueeze(-1)

    # ---- refinement
    def geo_init(self, geo, fl, fr, levels: int):
        """The lookup pyramids: the filtered volume [B, D, H, W, C] as rows [B*H*W, C, D] and the cosine all-pairs
        correlation of each image row [B*H*W, W]; each further level averages neighbour pairs along the last axis."""
        B, D, H, W, C = geo.shape
        g = geo.float().permute(0, 2, 3, 4, 1).reshape(B * H * W, C, D)
        l, r = F.normalize(fl.float(), dim=-1), F.normalize(fr.float(), dim=-1)
        corr = torch.einsum("bhic,bhjc->bhij", l, r).reshape(B * H * W, W)
        gp, cp = [g], [corr]
        for _ in range(levels - 1):
            gp.append(0.5 * (gp[-1][..., 0:-1:2] + gp[-1][..., 1::2]))
            cp.append(0.5 * (cp[-1][..., 0:-1:2] + cp[-1][..., 1::2]))
        return {"geo": gp, "corr": cp, "shape": (B, H, W), "radius": None}

    @staticmethod
    def _tent(values, x):
        """Linear interpolation of rows `values` [N, ..., L] at positions x [N, K] (pixel units), zero outside
        [0, L-1]: sum_j max(0, 1 - |x - j|) * v[j]. This equals grid_sample(align_corners=True, zeros padding)."""
        L = values.shape[-1]
        j = torch.arange(L, dtype=x.dtype)
        w = torch.clamp(1 - (x.unsqueeze(-1) - j).abs(), min=0)          # [N, K, L]
        if values.dim() == 3:
            return torch.einsum("ncl,nkl->nck", values, w)
        return torch.einsum("nl,nkl->nk", values, w)

    def geo_lookup(self, pyr, disp, radius: int):
        """disp [B, H, W, 1] (fp32) -> [B, H, W, levels * (C*(2r+1) + (2r+1))], ordered per level as the volume taps
        (channel-major, tap-minor) then the correlation taps."""
        B, H, W = pyr["shape"]
        d = disp.float().reshape(B * H * W, 1)
        dx = torch.arange(-radius, radius + 1, dtype=torch.float32).view(1, -1)
        cols = torch.arange(W, dtype=torch.float32).repeat(B * H).view(-1, 1)
        out = []
        for i, (g, c) in enumerate(zip(pyr["geo"], pyr["corr"])):
            out.append(self._tent(g, d / 2 ** i + dx).reshape(B * H * W, -1))
            out.append(self._tent(c, cols / 2 ** i - d / 2 ** i + dx))
        return torch.cat(out, dim=-1).reshape(B, H, W, -1)

    def context_upsample(self, disp, w):
        """disp [B, h, w, 1] at 1/4, w [B, 4h, 4w, 9] softmaxed -> [B, 4h, 4w]: the convex combination of the 3x3
        neighbourhood (zero padded) of each low-res pixel, nearest-upsampled."""
        B, h, ww, _ = disp.shape
        u = F.unfold(disp.permute(0, 3, 1, 2), kernel_size=3, padding=1).reshape(B, 9, h, ww)
        u = F.interpolate(u, (h * 4, ww * 4), mode="nearest")
        return (u * w.permute(0, 3, 1, 2)).sum(1)

    def softmax(self, x, dim=-1):
        return torch.softmax(x, dim=dim)
