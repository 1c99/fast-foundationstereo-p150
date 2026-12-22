"""The TTNN backend of `tt_ffs.model`, with the names and contracts of `reference.torch_ops.TorchOps`.

A tensor is a `DT`: a ttnn tensor [1, 1, rows, C] in DRAM, with its logical channels-last shape, in TILE layout or,
for a volume, ROW_MAJOR. Volumes keep their channel axis padded to a multiple of 32 with zero channels (conv3d needs
it); every op on a volume keeps those channels at zero. conv3d reads and writes ROW_MAJOR [B, D, H, W, C] and its
output stays ROW_MAJOR: the activations, adds and gates between conv3d layers run on it in place
(tt/rm_eltwise.py), and the ops that need tiles convert at their entry (`_tiled`).

Every op runs on the device; `host_calls` stays empty and the evidence of every run records it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
import ttnn

from ..host import decompositions as dec
from ..reference.volume_oracle import gx_matrix
from .lookup_kernel import fused_geo_lookup
from .phase_shuffle import phase_shuffle
from .rm_eltwise import rm_eltwise
from .volume_kernel import fused_cost_volume
from .profiles import PROFILES, Profile

DRAM = ttnn.DRAM_MEMORY_CONFIG
RM = ttnn.ROW_MAJOR_LAYOUT


def pad32(c: int) -> int:
    return -(-c // 32) * 32


@dataclass
class DT:
    t: object
    shape: tuple

    @property
    def rows(self) -> int:
        return math.prod(self.shape[:-1])

    @property
    def c(self) -> int:
        return self.shape[-1]


class TTOps:
    name = "tt"

    def __init__(self, device, profile: str | Profile = "accurate"):
        self.device = device
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.part = "backbone"
        self.grid = device.compute_with_storage_grid_size()
        self.host_calls: dict[str, int] = {}
        self._consts: dict = {}

    # ------------------------------------------------------------------ configuration
    def sync(self):
        ttnn.synchronize_device(self.device)

    def begin(self, part: str):
        """Layers built after this call belong to `part` ('backbone' or 'refine') for the precision profile."""
        self.part = part

    def _wdtype(self):
        name = self.profile.refine_weight_dtype if self.part == "refine" else self.profile.weight_dtype
        return getattr(ttnn, name)

    def _kcfg(self, fidelity: str | None = None):
        fid = fidelity or (self.profile.refine_fidelity if self.part == "refine" else self.profile.fidelity)
        return ttnn.init_device_compute_kernel_config(
            self.device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)

    # ------------------------------------------------------------------ host boundary
    def _tile(self, t: torch.Tensor, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                               memory_config=DRAM)

    def upload(self, x: torch.Tensor, dtype=ttnn.bfloat16) -> DT:
        shape = tuple(x.shape)
        return DT(self._tile(x.float().reshape(1, 1, -1, shape[-1]), dtype), shape)

    def download(self, x: DT) -> torch.Tensor:
        t = ttnn.to_torch(x.t).float()
        return t.reshape(-1, t.shape[-1])[: x.rows, : x.c].reshape(x.shape)

    def shape(self, x: DT):
        return x.shape

    def _like(self, x: DT, t, c: int | None = None) -> DT:
        return DT(t, x.shape[:-1] + (c if c is not None else x.c,))

    def _tiled(self, x: DT) -> DT:
        return self._like(x, ttnn.to_layout(x.t, ttnn.TILE_LAYOUT, memory_config=DRAM)) if x.t.layout == RM else x

    def _rows_rm(self, x: DT):
        return x.t if x.t.layout == RM else ttnn.to_layout(x.t, RM, memory_config=DRAM)

    # ------------------------------------------------------------------ batch and token views
    def cat_batch(self, xs):
        t = ttnn.concat([x.t for x in xs], dim=2, memory_config=DRAM)
        return DT(t, (sum(x.shape[0] for x in xs),) + xs[0].shape[1:])

    def take_batch(self, x: DT, i: int) -> DT:
        per = x.rows // x.shape[0]
        t = ttnn.slice(x.t, [0, 0, i * per, 0], [1, 1, (i + 1) * per, x.t.shape[-1]], memory_config=DRAM)
        return DT(t, (1,) + x.shape[1:])

    def tokens(self, x: DT) -> DT:
        B, H, W, C = x.shape
        return DT(x.t, (B, H * W, C))

    def untokens(self, t: DT, shape) -> DT:
        return DT(t.t, tuple(shape))

    def add_const(self, x: DT, c: torch.Tensor) -> DT:
        B = x.shape[0]
        const = self._const(("add_const", id(c), B), lambda: self._tile(
            c.float().repeat(B, 1).reshape(1, 1, -1, c.shape[-1]), x.t.dtype))
        return self._like(x, ttnn.add(x.t, const, memory_config=DRAM))

    def to_fp32(self, x: DT) -> DT:
        return self._like(x, ttnn.typecast(x.t, ttnn.float32))

    def add_fp32(self, a: DT, b: DT) -> DT:
        bt = b.t if b.t.dtype == ttnn.float32 else ttnn.typecast(b.t, ttnn.float32)
        return self._like(a, ttnn.add(a.t, bt, memory_config=DRAM))

    # ------------------------------------------------------------------ layers
    def linear(self, w, b=None, act=None):
        wt = self._tile(w.float().t().contiguous(), self._wdtype())
        bt = None if b is None else self._tile(b.float().reshape(1, -1))
        kcfg, cout = self._kcfg(), w.shape[0]

        def run(x: DT) -> DT:
            y = ttnn.linear(x.t, wt, bias=bt, compute_kernel_config=kcfg, dtype=ttnn.bfloat16, memory_config=DRAM)
            return self.act(DT(y, x.shape[:-1] + (cout,)), act)
        return run

    def layernorm(self, w, b, eps):
        wt, bt = self._tile(w.float().reshape(1, -1)), self._tile(b.float().reshape(1, -1))
        kcfg = self._kcfg("HiFi4")
        return lambda x: self._like(x, ttnn.layer_norm(x.t, weight=wt, bias=bt, epsilon=eps,
                                                       compute_kernel_config=kcfg, memory_config=DRAM))

    def conv2d(self, w, b=None, stride=1, padding=0, groups=1, act=None):
        cout, cin_g, kh, kw = w.shape
        if kh == kw == 1 and groups == 1 and stride == 1:
            return self.linear(w[:, :, 0, 0], b, act)
        state = {"w": ttnn.from_torch(w.float(), dtype=ttnn.bfloat16),
                 "b": None if b is None else ttnn.from_torch(b.float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16)}
        wdtype, kcfg = self._wdtype(), self._kcfg()

        def run(x: DT) -> DT:
            B, H, W, C = x.shape
            cfg = ttnn.Conv2dConfig(weights_dtype=wdtype, deallocate_activation=False)
            y, (ho, wo), (state["w"], state["b"]) = ttnn.conv2d(
                input_tensor=x.t, weight_tensor=state["w"], bias_tensor=state["b"], in_channels=C,
                out_channels=cout, device=self.device, kernel_size=(kh, kw), stride=(stride, stride),
                padding=(padding, padding), dilation=(1, 1), groups=groups, batch_size=B, input_height=H,
                input_width=W, conv_config=cfg, compute_config=kcfg, return_output_dim=True,
                return_weights_and_bias=True, dtype=ttnn.bfloat16)
            y = ttnn.to_memory_config(y, DRAM)
            y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
            y = ttnn.reshape(y, (1, 1, B * ho * wo, cout))
            return self.act(DT(y, (B, ho, wo, cout)), act)
        return run

    def deconv2d(self, w, b=None, stride=2, padding=1, act=None):
        cin, cout, kh, kw = w.shape
        state = {"w": ttnn.from_torch(w.float(), dtype=ttnn.bfloat16),
                 "b": None if b is None else ttnn.from_torch(b.float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16)}
        wdtype, kcfg = self._wdtype(), self._kcfg()

        def run(x: DT) -> DT:
            B, H, W, C = x.shape
            cfg = ttnn.Conv2dConfig(weights_dtype=wdtype, deallocate_activation=False)
            y, (ho, wo), (state["w"], state["b"]) = ttnn.conv_transpose2d(
                input_tensor=x.t, weight_tensor=state["w"], bias_tensor=state["b"], in_channels=C,
                out_channels=cout, device=self.device, kernel_size=(kh, kw), stride=(stride, stride),
                padding=(padding, padding), output_padding=(0, 0), dilation=(1, 1), groups=1, batch_size=B,
                input_height=H, input_width=W, conv_config=cfg, compute_config=kcfg, return_output_dim=True,
                return_weights_and_bias=True, dtype=ttnn.bfloat16)
            y = ttnn.to_memory_config(y, DRAM)
            y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
            y = ttnn.reshape(y, (1, 1, B * ho * wo, cout))
            return self.act(DT(y, (B, ho, wo, cout)), act)
        return run

    # ---- conv3d on channel-padded ROW_MAJOR volumes
    def _vol_in(self, x: DT, cphys: int):
        B, D, H, W, _ = x.shape
        t = x.t
        if t.shape[-1] != cphys:
            t = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, cphys - t.shape[-1])], 0.0)
        return ttnn.reshape(self._rows_rm(DT(t, x.shape)), (B, D, H, W, cphys))

    def _vol_out(self, y, shape, c_logical: int) -> DT:
        B, D, H, W, C = y.shape
        return DT(ttnn.reshape(y, (1, 1, B * D * H * W, C)), (B, D, H, W, c_logical))

    def _conv3d_layer(self, w, b, stride, padding):
        """conv3d with weights padded to 32-multiples on both channel axes; output keeps zero pad channels."""
        from .blocking import conv3d_blocking
        cout, cin = w.shape[:2]
        cinp, coutp = pad32(cin), pad32(cout)
        wp = torch.zeros(coutp, cinp, *w.shape[2:])
        wp[:cout, :cin] = w.float()
        bp = torch.zeros(coutp)
        if b is not None:
            bp[:cout] = b.float()
        kernel = tuple(w.shape[2:])
        stride = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
        padding = (padding,) * 3 if isinstance(padding, int) else tuple(padding)
        bt = ttnn.from_torch(bp.reshape(1, -1), device=self.device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        kcfg, wdtype, prepared = self._kcfg(), self._wdtype(), {}

        def run_vol(xv, dhw):
            out = tuple((i + 2 * p - k) // s + 1 for i, k, s, p in zip(dhw, kernel, stride, padding))
            cin_b, cout_b, t_b, h_b, w_b = conv3d_blocking(cinp, coutp, kernel, out, stride)
            if cin_b not in prepared:
                prepared[cin_b] = ttnn.experimental.prepare_conv3d_weights(
                    weight_tensor=ttnn.from_torch(wp, dtype=ttnn.bfloat16), groups=1, C_in_block=cin_b,
                    alignment=32, device=self.device)
            cfg = ttnn.Conv3dConfig(weights_dtype=wdtype, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=t_b,
                                    H_out_block=h_b, W_out_block=w_b, C_in_block=cin_b, C_out_block=cout_b,
                                    compute_with_storage_grid_size=self.grid)
            return ttnn.experimental.conv3d(
                input_tensor=xv, weight_tensor=prepared[cin_b], device=self.device, bias_tensor=bt,
                dtype=ttnn.bfloat16, output_channels=coutp, kernel_size=kernel, stride=stride, padding=padding,
                config=cfg, compute_kernel_config=kcfg, memory_config=DRAM)
        return run_vol, cinp, cout

    def conv3d(self, w, b=None, stride=1, padding=0, act=None):
        run_vol, cinp, cout = self._conv3d_layer(w, b, stride, padding)

        def run(x: DT) -> DT:
            y = run_vol(self._vol_in(x, cinp), x.shape[1:4])
            return self.act(self._vol_out(y, None, cout), act)
        return run

    def deconv3d(self, w, b=None, stride=2, padding=1, output_padding=0, act=None):
        """Stride-2 ConvTranspose3d as 8 parity conv3d with 2x2x2 kernels and a pixel shuffle
        (host/decompositions.py `deconv3d_by_phases`)."""
        assert stride == 2
        cin, cout = w.shape[:2]
        cache: dict = {}

        def run(x: DT) -> DT:
            B, D, H, W, _ = x.shape
            if not cache:
                pads, subs = dec.phase_weights(w.float(), padding, output_padding, (D, H, W))
                cache["pads"] = pads
                cache["phases"] = []
                for i, a in enumerate(itertools.product((0, 1), repeat=3)):
                    start, sub = subs[a]
                    layer = self._conv3d_layer(sub, b, 1, 0)
                    cache["phases"].append((start, layer))
            pads = cache["pads"]
            cinp = cache["phases"][0][1][1]
            xv = self._vol_in(x, cinp)
            xv = ttnn.pad(xv, [(0, 0), pads[0], pads[1], pads[2], (0, 0)], 0.0)
            ys = []
            for (sd, sh, sw), (run_vol, _, _) in cache["phases"]:
                xs = ttnn.slice(xv, [0, sd, sh, sw, 0], [B, sd + D + 1, sh + H + 1, sw + W + 1, cinp])
                ys.append(run_vol(xs, (D + 1, H + 1, W + 1)))
            return self._vol_out(phase_shuffle(ys, act), None, cout)
        return run

    # ------------------------------------------------------------------ elementwise
    def act(self, x: DT, kind):
        if kind is None:
            return x
        if x.t.layout == RM and kind in ("relu", "leaky"):
            return self._like(x, rm_eltwise(x.t, kind))
        t = self._tiled(x).t
        y = {"relu": lambda: ttnn.relu(t), "leaky": lambda: ttnn.leaky_relu(t, negative_slope=0.01),
             "gelu": lambda: ttnn.gelu(t, fast_and_approximate_mode=False), "sigmoid": lambda: ttnn.sigmoid(t),
             "tanh": lambda: ttnn.tanh(t)}[kind]()
        return self._like(x, y)

    def add(self, a: DT, b: DT, act=None) -> DT:
        if RM in (a.t.layout, b.t.layout):
            mode = {None: "add", "relu": "add_relu"}[act]
            return self._like(a, rm_eltwise(self._rows_rm(a), mode, self._rows_rm(b)))
        return self.act(self._like(a, ttnn.add(a.t, b.t, memory_config=DRAM)), act)

    def sub(self, a: DT, b: DT) -> DT:
        return self._like(a, ttnn.subtract(a.t, b.t, memory_config=DRAM))

    def mul(self, a: DT, b: DT) -> DT:
        return self._like(a if a.c >= b.c else b, ttnn.multiply(a.t, b.t, memory_config=DRAM))

    def scale(self, x: DT, s: float) -> DT:
        return self._like(x, ttnn.multiply(x.t, s, memory_config=DRAM))

    def cat(self, xs):
        if len(xs) == 1:
            return xs[0]
        dtype = xs[0].t.dtype
        ts = [x.t if x.t.dtype == dtype else ttnn.typecast(x.t, dtype) for x in xs]
        return DT(ttnn.concat(ts, dim=3, memory_config=DRAM), xs[0].shape[:-1] + (sum(x.c for x in xs),))

    def split(self, x: DT, sizes):
        out, c0 = [], 0
        for s in sizes:
            out.append(DT(ttnn.slice(x.t, [0, 0, 0, c0], [1, 1, x.t.shape[2], c0 + s], memory_config=DRAM),
                          x.shape[:-1] + (s,)))
            c0 += s
        return out

    def softmax(self, x: DT, dim=-1):
        assert dim == -1
        return self._like(x, ttnn.softmax(x.t, dim=-1, numeric_stable=True, compute_kernel_config=self._kcfg("HiFi4")))

    def instance_norm(self, x: DT, eps=1e-5, act=None):
        B, H, W, C = x.shape
        t = ttnn.typecast(ttnn.reshape(x.t, (1, B, H * W, C)), ttnn.float32)
        mean = ttnn.mean(t, dim=2, keepdim=True)
        xc = ttnn.subtract(t, mean)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=2, keepdim=True)
        y = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, eps)))
        y = ttnn.typecast(ttnn.reshape(y, (1, 1, B * H * W, C)), ttnn.bfloat16)
        return self.act(self._like(x, y), act)

    def channel_attention(self, x: DT, fc1, fc2):
        B, H, W, C = x.shape
        t = ttnn.reshape(x.t, (1, B, H * W, C))
        avg = DT(ttnn.reshape(ttnn.mean(t, dim=2, keepdim=True), (1, 1, B, C)), (B, 1, 1, C))
        mx = DT(ttnn.reshape(ttnn.max(t, dim=2, keepdim=True), (1, 1, B, C)), (B, 1, 1, C))
        gate = ttnn.sigmoid(ttnn.add(fc2(fc1(avg)).t, fc2(fc1(mx)).t))
        gate = ttnn.reshape(gate, (1, B, 1, C))
        return self._like(x, ttnn.reshape(ttnn.multiply(t, gate), (1, 1, B * H * W, C)))

    def spatial_attention(self, x: DT, conv7):
        m = ttnn.mean(x.t, dim=3, keepdim=True)
        mx = ttnn.max(x.t, dim=3, keepdim=True)
        return conv7(self._like(x, ttnn.concat([m, mx], dim=3), 2))

    def broadcast_d(self, att: DT, cv: DT) -> DT:
        B, D, H, W, _ = cv.shape
        cp = cv.t.shape[-1]
        g = ttnn.sigmoid(att.t)
        if g.shape[-1] != cp:
            g = ttnn.pad(g, [(0, 0), (0, 0), (0, 0), (0, cp - g.shape[-1])], 0.0)
        g = ttnn.reshape(g, (1, 1, H * W, cp))
        if cv.t.layout == RM:
            return DT(rm_eltwise(cv.t, "gate", ttnn.to_layout(g, RM, memory_config=DRAM)), cv.shape)
        y = ttnn.multiply(ttnn.reshape(cv.t, (1, D, H * W, cp)), g, memory_config=DRAM)
        return DT(ttnn.reshape(y, (1, 1, D * H * W, cp)), cv.shape)

    # ------------------------------------------------------------------ backbone composites
    def xca(self, x: DT, qkv, proj, temperature: torch.Tensor, heads: int) -> DT:
        B, N, C = x.shape
        ch = C // heads
        t = qkv(x).t                                                       # [1, 1, B*N, 3C]
        t = ttnn.reshape(t, (B, N, 3 * heads, ch))
        t = ttnn.permute(t, (0, 2, 3, 1))                                  # [B, 3h, ch, N]
        q = ttnn.slice(t, [0, 0, 0, 0], [B, heads, ch, N])
        k = ttnn.slice(t, [0, heads, 0, 0], [B, 2 * heads, ch, N])
        v = ttnn.slice(t, [0, 2 * heads, 0, 0], [B, 3 * heads, ch, N])
        q32, k32 = ttnn.typecast(q, ttnn.float32), ttnn.typecast(k, ttnn.float32)
        qn = ttnn.multiply(q32, ttnn.rsqrt(ttnn.maximum(ttnn.sum(ttnn.multiply(q32, q32), dim=3, keepdim=True), 1e-24)))
        kn = ttnn.multiply(k32, ttnn.rsqrt(ttnn.maximum(ttnn.sum(ttnn.multiply(k32, k32), dim=3, keepdim=True), 1e-24)))
        kcfg = self._kcfg("HiFi4")
        attn = ttnn.matmul(ttnn.typecast(qn, ttnn.bfloat16), ttnn.typecast(kn, ttnn.bfloat16), transpose_b=True,
                           compute_kernel_config=kcfg, dtype=ttnn.float32)
        temp = self._const(("xca_temp", id(temperature), B), lambda: self._tile(
            temperature.float().reshape(1, heads, 1, 1).expand(B, heads, 1, 1).contiguous(), ttnn.float32))
        attn = ttnn.softmax(ttnn.multiply(attn, temp), dim=-1, numeric_stable=True, compute_kernel_config=kcfg)
        o = ttnn.matmul(ttnn.typecast(attn, ttnn.bfloat16), v, compute_kernel_config=kcfg, dtype=ttnn.bfloat16)
        o = ttnn.permute(o, (0, 3, 1, 2))                                  # [B, N, h, ch]
        o = ttnn.reshape(o, (1, 1, B * N, C))
        return proj(DT(o, (B, N, C)))

    # ------------------------------------------------------------------ cost volumes
    def _group_matrix(self, c: int, groups: int, dtype=ttnn.float32):
        g = torch.zeros(c, groups)
        for i in range(groups):
            g[i * (c // groups):(i + 1) * (c // groups), i] = 1.0
        return self._tile(g, dtype)

    def _shifter(self, t, H: int, W: int, C: int, max_shift: int):
        """For rows [1, 1, H*W, C] of an image: a function s -> the image shifted right by s along W (zeros enter),
        cut from one row-major copy padded once with max_shift zero columns."""
        x = ttnn.to_layout(ttnn.reshape(t, (1, H, W, C)), ttnn.ROW_MAJOR_LAYOUT)
        x = ttnn.pad(x, [(0, 0), (0, 0), (max_shift, 0), (0, 0)], 0.0)

        def shifted(s: int):
            if s == 0:
                return t
            y = ttnn.slice(x, [0, 0, max_shift - s, 0], [1, H, max_shift - s + W, C])
            return ttnn.to_layout(ttnn.reshape(y, (1, 1, H * W, C)), ttnn.TILE_LAYOUT)
        return shifted

    def _gwc_features(self, fl: DT, fr: DT, groups: int, normalize: bool):
        C = fl.c
        kcfg = self._kcfg("HiFi4")
        G = self._const(("group", C, groups), lambda: self._group_matrix(C, groups))
        l, r = ttnn.typecast(fl.t, ttnn.float32), ttnn.typecast(fr.t, ttnn.float32)
        if not normalize:
            return l, r
        GT = self._const(("group_t", C, groups), lambda: self._tile(self.download_group_t(C, groups), ttnn.float32))

        def unit(t):
            n2 = ttnn.matmul(ttnn.multiply(t, t), G, compute_kernel_config=kcfg)
            inv = ttnn.rsqrt(ttnn.maximum(n2, 1e-24))
            return ttnn.multiply(t, ttnn.matmul(inv, GT, compute_kernel_config=kcfg))
        return unit(l), unit(r)

    def cost_volume(self, fl: DT, fr: DT, pl: DT, pr: DT, maxdisp: int, groups: int, normalize: bool = True,
                    shift: int = 0) -> DT:
        """[gwc_volume | concat_volume] along channels, [1, D, H, W, groups + 2P] bf16, as one fused kernel
        (tt/volume_kernel.py, math in reference/volume_oracle.py) on the same fp32 l, r as gwc_volume. shift != 0 (the
        'gwc_shift' negative control) shifts the gwc part by d + shift but the concat part by d, which the kernel's
        single window does not do, so it keeps the per-disparity ttnn path."""
        if shift:
            return self.cat([self.gwc_volume(fl, fr, maxdisp, groups, normalize, shift),
                             self.concat_volume(pl, pr, maxdisp)])
        _, H, W, C = fl.shape
        P = pl.c
        l, r = self._gwc_features(fl, fr, groups, normalize)
        rm = lambda t: ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        pf, prf = (ttnn.typecast(t.t, ttnn.float32) for t in (pl, pr))
        gx = self._const(("vol_gx", C, groups, P), lambda: self._tile(gx_matrix(C, groups, P), ttnn.float32))
        return DT(fused_cost_volume(l, pf, rm(r), rm(prf), gx, W, maxdisp), (1, maxdisp, H, W, groups + 2 * P))

    def gwc_volume(self, fl: DT, fr: DT, maxdisp: int, groups: int, normalize: bool = True, shift: int = 0) -> DT:
        _, H, W, C = fl.shape
        kcfg = self._kcfg("HiFi4")
        G = self._const(("group", C, groups), lambda: self._group_matrix(C, groups))
        l, r = self._gwc_features(fl, fr, groups, normalize)
        planes = []
        shifted = self._shifter(r, H, W, C, maxdisp + shift)
        for d in range(maxdisp):
            rs = shifted(d + shift)
            planes.append(ttnn.matmul(ttnn.multiply(l, rs), G, compute_kernel_config=kcfg, dtype=ttnn.bfloat16))
        vol = ttnn.concat(planes, dim=2)
        return DT(vol, (1, maxdisp, H, W, groups))

    @staticmethod
    def download_group_t(c: int, groups: int) -> torch.Tensor:
        g = torch.zeros(groups, c)
        for i in range(groups):
            g[i, i * (c // groups):(i + 1) * (c // groups)] = 1.0
        return g

    def concat_volume(self, pl: DT, pr: DT, maxdisp: int) -> DT:
        _, H, W, C = pl.shape
        planes = []
        shifted = self._shifter(pr.t, H, W, C, maxdisp)
        for d in range(maxdisp):
            planes.append(ttnn.concat([pl.t, shifted(d)], dim=3))
        return DT(ttnn.concat(planes, dim=2), (1, maxdisp, H, W, 2 * C))

    # ------------------------------------------------------------------ cost filtering composites
    def attention_params(self, raw: dict) -> dict:
        """Device layers of the disparity transformer and the constant selection matrices of its head mixing."""
        C = raw["q_w"].shape[0]
        lin = lambda n, act=None: self.linear(raw[f"{n}_w"], raw[f"{n}_b"], act)
        p = {"q": lin("q"), "k": lin("k"), "v": lin("v"), "out": lin("out"), "fc1": lin("fc1", "gelu"),
             "fc2": lin("fc2"), "norm1": self.layernorm(raw["norm1_w"], raw["norm1_b"], 1e-5),
             "norm2": self.layernorm(raw["norm2_w"], raw["norm2_b"], 1e-5), "pos": raw["pos"], "C": C}
        return p

    def _head_mix_consts(self, C: int, heads: int):
        """For tokens whose C channels are `heads` slices of width e: S[j] [C, C] tiles slice j across all slices;
        G [C, heads] sums each slice; Sum [h*h, h] and Rep [h, h*h] reduce and spread over j for fixed i in the
        (j, i) score layout; E[j] [h*h, C] spreads score (j, i) over slice i."""
        h, e = heads, C // heads

        def make():
            S, E = [], []
            for j in range(h):
                m = torch.zeros(C, C)
                for i in range(h):
                    m[j * e:(j + 1) * e, i * e:(i + 1) * e] = torch.eye(e)
                S.append(self._tile(m, ttnn.bfloat16))
                m = torch.zeros(h * h, C)
                for i in range(h):
                    m[j * h + i, i * e:(i + 1) * e] = 1.0
                E.append(self._tile(m, ttnn.float32))
            G = torch.zeros(C, h)
            for i in range(h):
                G[i * e:(i + 1) * e, i] = 1.0
            Sum = torch.zeros(h * h, h)
            for j in range(h):
                Sum[j * h:(j + 1) * h] = torch.eye(h)
            return {"S": S, "E": E, "G": self._tile(G, ttnn.float32), "Sum": self._tile(Sum, ttnn.float32),
                    "Rep": self._tile(Sum.t().contiguous(), ttnn.float32)}
        return self._const(("head_mix", C, h), make)

    def disparity_attention(self, cv: DT, p: dict, heads: int) -> DT:
        """One post-norm transformer layer over the D axis; the checkpoint's attention runs over the heads axis of
        each token (see TorchOps), so it is computed as dense [T, C] products with selection matrices."""
        B, D, H, W, C = cv.shape
        T, cp = B * H * W * D, cv.t.shape[-1]
        kcfg = self._kcfg("HiFi4")
        k = self._head_mix_consts(C, heads)
        cv = self._tiled(cv)
        x = ttnn.transpose(ttnn.reshape(cv.t, (1, D, H * W, cp)), 1, 2)             # [1, HW, D, cp]
        x = ttnn.slice(ttnn.reshape(x, (1, 1, T, cp)), [0, 0, 0, 0], [1, 1, T, C])
        pos = self._const(("dpos", D, H * W), lambda: self._tile(p["pos"][:D].float().repeat(H * W, 1).reshape(1, 1, T, C)))
        x = DT(ttnn.add(x, pos), (1, T, C))
        q, kk, v = p["q"](x).t, p["k"](x).t, p["v"](x).t
        scores = [ttnn.matmul(ttnn.multiply(q, ttnn.matmul(kk, k["S"][j], compute_kernel_config=kcfg)), k["G"],
                              compute_kernel_config=kcfg, dtype=ttnn.float32) for j in range(heads)]
        scores = [ttnn.multiply(s_, 1.0 / math.sqrt(C // heads)) for s_ in scores]    # j -> [1, 1, T, i]
        m = scores[0]
        for s_ in scores[1:]:
            m = ttnn.maximum(m, s_)                                                       # max over j, per i
        ex = ttnn.exp(ttnn.concat([ttnn.subtract(s_, m) for s_ in scores], dim=3))      # [1, 1, T, (j, i)]
        den = ttnn.matmul(ttnn.matmul(ex, k["Sum"], compute_kernel_config=kcfg), k["Rep"], compute_kernel_config=kcfg)
        a = ttnn.multiply(ex, ttnn.reciprocal(den))
        o = None
        for j in range(heads):
            term = ttnn.multiply(ttnn.matmul(a, k["E"][j], compute_kernel_config=kcfg),
                                 ttnn.matmul(v, k["S"][j], compute_kernel_config=kcfg, dtype=ttnn.float32))
            o = term if o is None else ttnn.add(o, term)
        o = DT(ttnn.typecast(o, ttnn.bfloat16), (1, T, C))
        x = p["norm1"](self.add(x, p["out"](o)))
        x = p["norm2"](self.add(x, p["fc2"](p["fc1"](x))))
        y = ttnn.transpose(ttnn.reshape(x.t, (1, H * W, D, C)), 1, 2)                # [1, D, HW, C]
        y = ttnn.reshape(y, (1, 1, T, C))
        y = ttnn.pad(y, [(0, 0), (0, 0), (0, 0), (0, cp - C)], 0.0)
        return DT(y, cv.shape)

    def trilinear_x4(self, x: DT) -> DT:
        """Separable, align_corners=False (host/decompositions.py `interp_matrix`): along each axis a right-multiply
        by the transposed [n, 4n] interpolation matrix, with the axis brought last by last-two-dim transposes."""
        B, D, H, W, C = x.shape
        cp = x.t.shape[-1]
        kcfg = self._kcfg("HiFi4")
        x = self._tiled(x)
        md, mh, mw = (self._const(("interp", n), lambda n=n: self._tile(dec.interp_matrix(n, 4).t().contiguous(),
                                                                         ttnn.bfloat16)) for n in (D, H, W))

        def along_last_but_one(t, m):
            # The batch axis is folded into the rows (the last dim is a multiple of 32, so both reshapes are tile
            # aligned): a [b, c, n] x [n, 4n] matmul with b in the thousands and c one tile ran on 5 cores for
            # 8.6 ms of the 268 ms forward (profile_ops.py); as one [b*c, n] x [n, 4n] product it spreads over the grid.
            _, b, n, c = t.shape
            t = ttnn.reshape(ttnn.transpose(t, -2, -1), (1, 1, b * c, n))
            t = ttnn.matmul(t, m, compute_kernel_config=kcfg, dtype=ttnn.bfloat16)
            return ttnn.transpose(ttnn.reshape(t, (1, b, c, 4 * n)), -2, -1)
        t = along_last_but_one(ttnn.reshape(x.t, (1, 1, D, H * W * cp)), md)          # [1, 1, 4D, HWc]
        t = along_last_but_one(ttnn.reshape(t, (1, 4 * D, H, W * cp)), mh)            # [1, 4D, 4H, Wc]
        t = along_last_but_one(ttnn.reshape(t, (1, 16 * D * H, W, cp)), mw)           # [1, 16DH, 4W, c]
        return DT(ttnn.reshape(t, (1, 1, 64 * D * H * W, cp)), (B, 4 * D, 4 * H, 4 * W, C))

    def soft_argmin(self, logits: DT):
        B, D, H, W, _ = logits.shape
        x = ttnn.slice(self._tiled(logits).t, [0, 0, 0, 0], [1, 1, D * H * W, 1])
        x = ttnn.typecast(ttnn.reshape(x, (1, 1, D, H * W)), ttnn.float32)
        x = ttnn.transpose(x, 2, 3)                                         # [1, 1, HW, D]
        prob = ttnn.softmax(x, dim=-1, numeric_stable=True, compute_kernel_config=self._kcfg("HiFi4"))
        ramp = self._const(("ramp", D), lambda: self._tile(torch.arange(D, dtype=torch.float32).reshape(D, 1),
                                                            ttnn.float32))
        disp = ttnn.matmul(prob, ramp, compute_kernel_config=self._kcfg("HiFi4"))
        return DT(prob, (B, H, W, D)), DT(disp, (B, H, W, 1))

    # ------------------------------------------------------------------ refinement
    def lookup_layout(self, C: int, K: int, levels: int) -> list[int]:
        """Channel order of `geo_lookup` here: per level the volume taps tap-major over the 32 padded volume
        channels, then the K correlation taps padded to a whole tile of columns. Entry i is the canonical channel
        (TorchOps order) of device channel i, or -1 for a zero pad channel."""
        cp, out, base = pad32(C), [], 0
        for _ in range(levels):
            for k in range(K):
                out += [base + c * K + k if c < C else -1 for c in range(cp)]
            base += C * K
            out += [base + k if k < K else -1 for k in range(pad32(K))]
            base += K
        return out

    def _const(self, key, make):
        if key not in self._consts:
            self._consts[key] = make()
        return self._consts[key]

    def _avg_pairs_rm(self, t, axis_len: int, c: int):
        """Row-major [A, B, L, c] -> [A, B, L // 2, c], the mean of neighbour pairs along L."""
        A, Bd = t.shape[0], t.shape[1]
        t = ttnn.reshape(t, (A, Bd, axis_len // 2, 2 * c))
        a = ttnn.slice(t, [0, 0, 0, 0], [A, Bd, axis_len // 2, c])
        b = ttnn.slice(t, [0, 0, 0, c], [A, Bd, axis_len // 2, 2 * c])
        return ttnn.multiply(ttnn.add(a, b), 0.5)

    def _pad_last(self, t):
        n = t.shape[-1]
        if n % 32 == 0:
            return t
        return ttnn.pad(t, [(0, 0)] * (len(t.shape) - 1) + [(0, pad32(n) - n)], 0.0)

    @staticmethod
    def _halve(n: int, rows: int) -> torch.Tensor:
        """[rows, n // 2]: the mean of neighbour pairs of the first n entries; rows past n are zero."""
        m = torch.zeros(rows, n // 2)
        for i in range(n // 2):
            m[2 * i, i] = m[2 * i + 1, i] = 0.5
        return m

    CORR_PAD = 5   # the correlation images cover x in [-5, W + 4], so a sample whose taps reach the row is in range

    def geo_init(self, geo: DT, fl: DT, fr: DT, levels: int, radius: int = 4):
        """Lookup sources for `fused_geo_lookup`, one row-major page per pixel.

        Volume: [1, 1, N, D_l * 32], the 32 padded channels of each disparity position in a row, sampled at the 2r+1
        tap positions. Correlation: the cosine all-pairs correlation of each image row, and for each pixel n a
        one-row image [1, 1, N, (W_l + 2 * CORR_PAD) * 32] whose channel c at position p holds
        corr_n(p - CORR_PAD + c - r) (zero outside the row); one linear sample at x then returns all 2r+1 taps,
        because linear interpolation commutes with an integer shift. Each coarser level averages neighbour pairs."""
        B, D, H, W, C = geo.shape
        geo = self._tiled(geo)
        gt = geo.t if geo.t.shape[-1] == pad32(C) else self._pad_last(geo.t)
        N, cp, K = H * W, pad32(C), 2 * radius + 1
        assert cp == 32, cp
        g = ttnn.transpose(ttnn.reshape(gt, (1, D, N, cp)), 1, 2)               # [1, N, D, cp]
        g = ttnn.to_layout(ttnn.reshape(g, (N, 1, D, cp)), ttnn.ROW_MAJOR_LAYOUT)
        C2 = fl.c
        kcfg = self._kcfg("HiFi4")
        ones = self._const(("ones", C2), lambda: self._tile(torch.ones(C2, 1), ttnn.float32))

        def unit(t):
            t = ttnn.typecast(t, ttnn.float32)
            n2 = ttnn.matmul(ttnn.multiply(t, t), ones, compute_kernel_config=kcfg)
            return ttnn.reshape(ttnn.multiply(t, ttnn.rsqrt(ttnn.maximum(n2, 1e-24))), (1, H, W, C2))
        corr = ttnn.matmul(unit(fl.t), unit(fr.t), transpose_b=True, compute_kernel_config=kcfg)   # [1, H, W, W]
        corr = ttnn.reshape(corr, (1, 1, N, W))
        geos, corrs, Ls, Ws = [g], [], [D], [W]
        for i in range(levels):
            if i:
                geos.append(self._avg_pairs_rm(geos[-1], Ls[-1], cp))
                Ls.append(Ls[-1] // 2)
                Ws.append(Ws[-1] // 2)
            sel = self._const(("corr_sel", W, i, K), lambda i=i: self._tile(self._corr_selector(W, i, K), ttnn.bfloat16))
            img = ttnn.matmul(corr, sel, compute_kernel_config=kcfg, dtype=ttnn.bfloat16)  # [1, 1, N, width*32]
            corrs.append(ttnn.to_layout(img, ttnn.ROW_MAJOR_LAYOUT))
        geos = [ttnn.reshape(t, (1, 1, N, L * cp)) for t, L in zip(geos, Ls)]
        return {"geo": geos, "corr": corrs, "L": Ls, "W": Ws, "shape": (B, H, W), "C": C}

    def _corr_selector(self, W: int, level: int, K: int) -> torch.Tensor:
        """[W, width * 32]: maps a full-resolution correlation row to the level's shifted-channel image,
        img[p, c] = corr_level(p - CORR_PAD + c - K // 2) (zero outside the row), corr_level averaging neighbour
        pairs `level` times. Entries are 0 or 2**-level, so the bf16 matmul with fp32 accumulation is exact up to
        the bf16 rounding of its output."""
        P, r = self.CORR_PAD, K // 2
        avg = torch.eye(W)
        for _ in range(level):
            avg = avg @ self._halve(avg.shape[1], avg.shape[1])
        Wl = avg.shape[1]
        width = Wl + 2 * P
        sel = torch.zeros(Wl, width, 32)
        for p in range(width):
            for c in range(K):
                j = p - P + c - r
                if 0 <= j < Wl:
                    sel[j, p, c] = 1.0
        return (avg @ sel.reshape(Wl, width * 32)).contiguous()

    def geo_lookup(self, pyr, disp: DT, radius: int) -> DT:
        """Channels in `lookup_layout` order, one `fused_geo_lookup` program (tt/lookup_kernel.py; the math is
        reference/lookup_windows.py)."""
        B, H, W = pyr["shape"]
        assert radius == 4 and len(pyr["geo"]) == 2, (radius, len(pyr["geo"]))
        y = fused_geo_lookup(ttnn.reshape(disp.t, (1, 1, B * H * W, 1)), pyr["geo"] + pyr["corr"], W)
        return DT(y, (B, H, W, y.shape[-1]))

    def context_upsample(self, disp: DT, w: DT) -> DT:
        """fp32 throughout: each low-res pixel's 3x3 neighbourhood [h*w, 1, 9] against the softmaxed weights of its
        4x4 output block [h*w, 16, 9], then the blocks back into image order."""
        B, h, ww, _ = disp.shape
        x = ttnn.to_layout(ttnn.reshape(disp.t, (1, h, ww, 1)), ttnn.ROW_MAJOR_LAYOUT)
        x = ttnn.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)], 0.0)
        taps = [ttnn.slice(x, [0, dy, dx, 0], [1, dy + h, dx + ww, 1]) for dy in range(3) for dx in range(3)]
        u = ttnn.reshape(ttnn.concat(taps, dim=3), (h * ww, 1, 1, 9))
        u = ttnn.to_layout(u, ttnn.TILE_LAYOUT)
        wt = ttnn.to_layout(ttnn.typecast(w.t, ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        wt = ttnn.reshape(wt, (h, 4, ww, 4 * 9))
        wt = ttnn.permute(wt, (0, 2, 1, 3))                                         # [h, w, 4, 4*9]
        wt = ttnn.to_layout(ttnn.reshape(wt, (h * ww, 1, 16, 9)), ttnn.TILE_LAYOUT)
        y = ttnn.sum(ttnn.multiply(wt, u), dim=3, keepdim=True)                     # [h*w, 1, 16, 1]
        y = ttnn.to_layout(ttnn.reshape(y, (h, ww, 4, 4)), ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.permute(y, (0, 2, 1, 3))                                           # [h, 4, w, 4]
        y = ttnn.to_layout(ttnn.reshape(y, (1, 1, h * 4 * ww * 4, 1)), ttnn.TILE_LAYOUT)
        return DT(y, (B, h * 4, ww * 4, 1))
