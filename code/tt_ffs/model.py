"""C-Fast-FoundationStereo (bp2) written once against an ops backend: `reference.torch_ops.TorchOps` (fp32 CPU) or
`tt.ops.TTOps` (TTNN on the p150).

The network, from the checkpoint's own module tree:
- feature: EdgeNeXt-small (stem 4x4/4, stages of 48/96/160/304 channels with depthwise 3/5/7/9 conv blocks and one
  split-depthwise transposed-attention block in stages 2-4), then three ConvTranspose up-paths with InstanceNorm and
  a 1x1 conv to 224 channels at 1/4. Left and right run as one batch of 2.
- volumes at 1/4: group-wise correlation (8 groups of 28 channels, L2-normalised) and a concat volume of 12-channel
  projections, 32 channels x 48 disparities.
- cost filtering: two conv3d with feature attention, an hourglass of conv3d / ConvTranspose3d with feature gates,
  a one-layer transformer over 12 disparity tokens, trilinear x4, a 3D ResNet block; a conv3d classifier; soft-argmin.
- refinement: 8 iterations of lookup (2 levels x 9 taps of the filtered volume and of the all-pairs correlation),
  motion encoder, selective ConvGRU (1x1 and 3x3 GRUs blended by a spatial attention map), disparity head.
- upsampling: a learned 3x3 convex combination to full resolution.
BatchNorm (eval) is folded into the preceding conv; InstanceNorm is computed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import DEFAULT, FFSConfig

BN_EPS = 1e-5
LN_EPS = 1e-6


def fold_bn(sd, conv: str, bn: str, bias: bool = False):
    """Conv weight and bias with an eval BatchNorm folded in."""
    w = sd[f"{conv}.weight"].double()
    b = sd[f"{conv}.bias"].double() if bias else torch.zeros(w.shape[0], dtype=torch.float64)
    s = sd[f"{bn}.weight"].double() / torch.sqrt(sd[f"{bn}.running_var"].double() + BN_EPS)
    shape = (-1,) + (1,) * (w.dim() - 1)
    return (w * s.view(shape)).float(), ((b - sd[f"{bn}.running_mean"].double()) * s + sd[f"{bn}.bias"].double()).float()


def fold_bn_deconv(sd, conv: str, bn: str):
    """ConvTranspose weight [Cin, Cout, ...] with an eval BatchNorm over Cout folded in."""
    w = sd[f"{conv}.weight"].double()
    s = sd[f"{bn}.weight"].double() / torch.sqrt(sd[f"{bn}.running_var"].double() + BN_EPS)
    shape = (1, -1) + (1,) * (w.dim() - 2)
    return (w * s.view(shape)).float(), (sd[f"{bn}.bias"].double() - sd[f"{bn}.running_mean"].double() * s).float()


def fourier_positions(hidden: int, H: int, W: int) -> torch.Tensor:
    """EdgeNeXt's Fourier position code before its 1x1 projection: [H*W, 2*hidden]."""
    scale, eps = 2 * math.pi, 1e-6
    y = torch.arange(1, H + 1, dtype=torch.float32).view(H, 1).expand(H, W)
    x = torch.arange(1, W + 1, dtype=torch.float32).view(1, W).expand(H, W)
    y = y / (H + eps) * scale
    x = x / (W + eps) * scale
    dim_t = torch.arange(hidden, dtype=torch.float32)
    dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / hidden)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=-1).flatten(2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=-1).flatten(2)
    return torch.cat((py, px), dim=-1).reshape(H * W, 2 * hidden)


def sinusoid_positions(d_model: int, length: int) -> torch.Tensor:
    pe = torch.zeros(length, d_model)
    pos = torch.arange(0, length).float().unsqueeze(1)
    div = (torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model)).exp()[None]
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


@dataclass
class Taps:
    """Stage outputs kept for the gates, channels-last on the backend. With `sync` set, each put also records the
    wall time since the previous one after `sync()` (a device barrier), for a per-stage time split."""
    want: bool = False
    out: dict = field(default_factory=dict)
    sync: object = None
    times: dict = field(default_factory=dict)
    _t: float | None = None

    def put(self, name, value):
        if self.want:
            self.out[name] = value
        if self.sync is not None:
            self.sync()
            now = time.perf_counter()
            if self._t is not None:
                self.times[name] = now - self._t
            self._t = now

    def start(self):
        if self.sync is not None:
            self.sync()
            self._t = time.perf_counter()


class FFSNetwork:
    def __init__(self, sd: dict, ops, cfg: FFSConfig = DEFAULT, controls: frozenset = frozenset()):
        """`controls` switches on negative controls: 'gwc_shift' (right shift off by one), 'no_normalize'."""
        self.ops, self.cfg, self.controls = ops, cfg, controls
        o = ops

        def conv(name, stride=1, padding=0, groups=1, act=None, bias=True):
            return o.conv2d(sd[f"{name}.weight"], sd.get(f"{name}.bias") if bias else None, stride, padding, groups, act)

        def conv3_bn(name, stride=1, padding=1, act="leaky"):
            w, b = fold_bn(sd, f"{name}.conv", f"{name}.bn")
            return o.conv3d(w, b, stride, padding, act)

        def reduced(name, k):
            w1, b1 = fold_bn(sd, f"{name}.conv1.0", f"{name}.conv1.1", bias=True)
            w2, b2 = fold_bn(sd, f"{name}.conv2.0", f"{name}.conv2.1", bias=True)
            return [o.conv3d(w1, b1, 1, (0, 1, 1), "relu"), o.conv3d(w2, b2, 1, (k // 2, 0, 0), "relu")]

        def feat_att(name):
            w1, b1 = fold_bn(sd, f"{name}.feat_att.0.conv", f"{name}.feat_att.0.bn")
            return [o.conv2d(w1, b1, act="leaky"), conv(f"{name}.feat_att.1")]

        def ln(name):
            return o.layernorm(sd[f"{name}.weight"], sd[f"{name}.bias"], LN_EPS)

        def conv_block(p, k):
            return {"dw": conv(f"{p}.conv_dw", padding=k // 2, groups=sd[f"{p}.conv_dw.weight"].shape[0]),
                    "norm": ln(f"{p}.norm"), "fc1": o.linear(sd[f"{p}.mlp.fc1.weight"], sd[f"{p}.mlp.fc1.bias"], "gelu"),
                    "fc2": o.linear(sd[f"{p}.mlp.fc2.weight"] * sd[f"{p}.gamma"][:, None],
                                    sd[f"{p}.mlp.fc2.bias"] * sd[f"{p}.gamma"])}

        def sdta(p, hw):
            C = sd[f"{p}.norm.weight"].shape[0]
            n = 0
            while f"{p}.convs.{n}.weight" in sd:
                n += 1
            width = sd[f"{p}.convs.0.weight"].shape[0]
            blk = {"convs": [conv(f"{p}.convs.{i}", padding=1, groups=width) for i in range(n)], "width": width,
                   "norm_xca": ln(f"{p}.norm_xca"), "norm": ln(f"{p}.norm"),
                   "qkv": o.linear(sd[f"{p}.xca.qkv.weight"], sd[f"{p}.xca.qkv.bias"]),
                   "proj": o.linear(sd[f"{p}.xca.proj.weight"] * sd[f"{p}.gamma_xca"][:, None],
                                    sd[f"{p}.xca.proj.bias"] * sd[f"{p}.gamma_xca"]),
                   "temperature": sd[f"{p}.xca.temperature"].reshape(1, -1, 1, 1), "heads": 8,
                   "fc1": o.linear(sd[f"{p}.mlp.fc1.weight"], sd[f"{p}.mlp.fc1.bias"], "gelu"),
                   "fc2": o.linear(sd[f"{p}.mlp.fc2.weight"] * sd[f"{p}.gamma"][:, None],
                                   sd[f"{p}.mlp.fc2.bias"] * sd[f"{p}.gamma"]), "C": C, "pos": None}
            if f"{p}.pos_embd.token_projection.weight" in sd:
                f = fourier_positions(32, *hw)
                w = sd[f"{p}.pos_embd.token_projection.weight"][:, :, 0, 0]
                blk["pos"] = (f.double() @ w.double().t() + sd[f"{p}.pos_embd.token_projection.bias"].double()).float()
            return blk

        # feature backbone
        o.begin("backbone")
        self.stem = conv("feature.stem.0", stride=4)
        self.stem_ln = ln("feature.stem.1")
        sizes = [(cfg.height // 4, cfg.width // 4), (cfg.height // 8, cfg.width // 8),
                 (cfg.height // 16, cfg.width // 16), (cfg.height // 32, cfg.width // 32)]
        kernels = [3, 5, 7, 9]
        self.stages, self.downs = [], [None]
        for s in range(4):
            if s:
                self.downs.append((ln(f"feature.stages.{s}.downsample.0"),
                                   conv(f"feature.stages.{s}.downsample.1", stride=2)))
            blocks, j = [], 0
            while f"feature.stages.{s}.blocks.{j}.norm.weight" in sd:
                p = f"feature.stages.{s}.blocks.{j}"
                blocks.append(("sdta", sdta(p, sizes[s])) if f"{p}.xca.qkv.weight" in sd else ("conv", conv_block(p, kernels[s])))
                j += 1
            self.stages.append(blocks)

        def up(name):
            return {"deconv": o.deconv2d(sd[f"{name}.conv1.conv.weight"], None, 2, 1),
                    "c1": conv(f"{name}.conv2.conv1", padding=1, bias=False),
                    "c2": conv(f"{name}.conv2.conv2", padding=1, bias=False)}
        self.up32, self.up16, self.up8 = up("feature.deconv32_16"), up("feature.deconv16_8"), up("feature.deconv8_4")
        self.conv4 = conv("feature.conv4")

        self.stem2_a = conv("stem_2.0.conv", stride=2, padding=1, bias=False)
        self.stem2_b = conv("stem_2.1", padding=1, bias=False)
        self.proj_cmb = conv("proj_cmb")

        # cost filtering
        self.cfa = [conv3_bn("corr_feature_att.layers.0"), conv3_bn("corr_feature_att.layers.1")]
        self.cfa_att = feat_att("corr_feature_att.layers.2")
        ca = "cost_agg"
        self.fa8 = [conv3_bn(f"{ca}.feature_att_8.layers.0", stride=2)] + reduced(f"{ca}.feature_att_8.layers.1", 17)
        self.fa8_att = feat_att(f"{ca}.feature_att_8.layers.2")
        self.fa16 = ([conv3_bn(f"{ca}.feature_att_16.layers.0", stride=2)] + reduced(f"{ca}.feature_att_16.layers.1", 13)
                     + reduced(f"{ca}.feature_att_16.layers.2", 3))
        self.c3 = [conv3_bn(f"{ca}.conv3.0", stride=2)] + reduced(f"{ca}.conv3.1", 17)
        self.fa32_att = feat_att(f"{ca}.feature_att_32")
        w, b = fold_bn_deconv(sd, f"{ca}.post32_to_16.upsample.0.conv", f"{ca}.post32_to_16.upsample.0.bn")
        self.p32_up = o.deconv3d(w, b, 2, 1, 1, "leaky")
        self.p32_att = feat_att(f"{ca}.post32_to_16.out.0")
        self.p32 = ([conv3_bn(f"{ca}.post32_to_16.out.1")] + reduced(f"{ca}.post32_to_16.out.2", 9)
                    + [conv3_bn(f"{ca}.post32_to_16.out.3")])
        w, b = fold_bn_deconv(sd, f"{ca}.post16_to_8.upsample.0.conv", f"{ca}.post16_to_8.upsample.0.bn")
        self.p16_up = o.deconv3d(w, b, 2, 1, 0, "leaky")
        self.p16_a = conv3_bn(f"{ca}.post16_to_8.out.0")
        self.p16_att = feat_att(f"{ca}.post16_to_8.out.1")
        self.p16_b = reduced(f"{ca}.post16_to_8.out.2", 9)
        w, b = fold_bn_deconv(sd, f"{ca}.conv1_up.conv", f"{ca}.conv1_up.bn")
        self.c1_up = o.deconv3d(w, b, 2, 1, 0, "leaky")
        self.p8_patch = conv3_bn(f"{ca}.post8_to_4.upsample.0", stride=4, padding=0, act=None)
        t = f"{ca}.post8_to_4.upsample.1.sa.0"
        raw = {k: sd[f"{t}.{n}"] for k, n in (
            ("q_w", "self_attn.q_proj.weight"), ("q_b", "self_attn.q_proj.bias"), ("k_w", "self_attn.k_proj.weight"),
            ("k_b", "self_attn.k_proj.bias"), ("v_w", "self_attn.v_proj.weight"), ("v_b", "self_attn.v_proj.bias"),
            ("out_w", "self_attn.out_proj.weight"), ("out_b", "self_attn.out_proj.bias"),
            ("fc1_w", "linear1.weight"), ("fc1_b", "linear1.bias"), ("fc2_w", "linear2.weight"),
            ("fc2_b", "linear2.bias"), ("norm1_w", "norm1.weight"), ("norm1_b", "norm1.bias"),
            ("norm2_w", "norm2.weight"), ("norm2_b", "norm2.bias"))}
        raw["pos"] = sinusoid_positions(raw["norm1_w"].shape[0], cfg.max_disp // 16)
        self.p8_attn = o.attention_params(raw)
        self.p8_a = conv3_bn(f"{ca}.post8_to_4.out.0")
        w1, b1 = fold_bn(sd, f"{ca}.post8_to_4.out.1.conv1", f"{ca}.post8_to_4.out.1.bn1")
        w2, b2 = fold_bn(sd, f"{ca}.post8_to_4.out.1.conv2", f"{ca}.post8_to_4.out.1.bn2")
        self.p8_res = (o.conv3d(w1, b1, 1, 1, "relu"), o.conv3d(w2, b2, 1, 1))
        self.classifier = o.conv3d(sd["classifier.layers.0.weight"], sd["classifier.layers.0.bias"], 1, 1)

        # context
        o.begin("refine")
        w, b = fold_bn(sd, "cnet.conv04.0.conv", "cnet.conv04.0.bn")
        self.cnet_net = o.conv2d(w, b, 1, 1, act="leaky")
        w, b = fold_bn(sd, "cnet.conv04.1.conv", "cnet.conv04.1.bn")
        self.cnet_inp = o.conv2d(w, b, 1, 1, act="leaky")
        self.cam = (o.conv2d(sd["cam.fc.0.weight"], None, act="relu"), o.conv2d(sd["cam.fc.2.weight"], None))
        self.sam = o.conv2d(sd["sam.samconv.weight"], None, 1, 3, act="sigmoid")

        # update block
        o.begin("refine")
        u = "update_block"
        layout = torch.tensor(o.lookup_layout(sd["classifier.layers.0.weight"].shape[1], 2 * cfg.corr_radius + 1, cfg.corr_levels))
        wc1 = sd[f"{u}.encoder.convc1.weight"][:, :, 0, 0]
        wc1 = torch.where(layout[None] >= 0, wc1[:, layout.clamp(min=0)], torch.zeros(()))
        self.enc = {"c1": o.linear(wc1, sd[f"{u}.encoder.convc1.bias"], "relu"), "c2": conv(f"{u}.encoder.convc2", padding=1, act="relu"),
                    "d1": conv(f"{u}.encoder.convd1", padding=3, act="relu"),
                    "d2": conv(f"{u}.encoder.convd2", padding=1, act="relu"),
                    "out": conv(f"{u}.encoder.conv", padding=1, act="relu")}
        g = f"{u}.gru04"
        self.gru = {"c0": conv(f"{g}.conv0.0", padding=1, act="relu"), "c1": conv(f"{g}.conv1.0", padding=1, act="relu")}
        for kind, pad in (("small", 0), ("large", 1)):
            self.gru[kind] = {n: conv(f"{g}.{kind}_gru.conv{n}", padding=pad, act=a)
                              for n, a in (("z", "sigmoid"), ("r", "sigmoid"), ("q", "tanh"))}
        dh = f"{u}.disp_head.conv"

        def enc_block(p):
            return {"dw": conv(f"{p}.dwconv", padding=3, groups=sd[f"{p}.dwconv.weight"].shape[0]),
                    "fc1": o.linear(sd[f"{p}.pwconv1.weight"], sd[f"{p}.pwconv1.bias"], "gelu"),
                    "fc2": o.linear(sd[f"{p}.pwconv2.weight"] * sd[f"{p}.gamma"][:, None],
                                    sd[f"{p}.pwconv2.bias"] * sd[f"{p}.gamma"])}
        self.dhead = {"c0": conv(f"{dh}.0", padding=1, act="relu"), "b2": enc_block(f"{dh}.2"),
                      "b3": enc_block(f"{dh}.3"), "c4": conv(f"{dh}.4", padding=1)}
        self.mask = (conv(f"{u}.mask.0", padding=1, act="relu"),
                     o.conv2d(sd[f"{u}.mask.2.weight"] * 0.25, sd[f"{u}.mask.2.bias"] * 0.25, 1, 1, act="relu"))
        self.spx2_up = o.deconv2d(sd["spx_2_gru.conv1.conv.weight"], None, 2, 1, "leaky")
        self.spx2_conv = conv("spx_2_gru.conv2.conv", padding=1, act="leaky", bias=False)
        self.spx = o.deconv2d(sd["spx_gru.0.weight"], sd["spx_gru.0.bias"], 2, 1)

    # ------------------------------------------------------------------ backbone
    def _conv_block(self, x, b):
        o = self.ops
        y = b["fc2"](b["fc1"](b["norm"](b["dw"](x))))
        return o.add(x, y)

    def _sdta(self, x, b):
        o = self.ops
        C, width = b["C"], b["width"]
        n = len(b["convs"])
        parts = o.split(x, [width] * n + [C - width * n])
        outs, sp = [], None
        for i in range(n):
            sp = parts[i] if i == 0 else o.add(sp, parts[i])
            sp = b["convs"][i](sp)
            outs.append(sp)
        y = o.cat(outs + [parts[n]])
        B, H, W, _ = o.shape(y)
        t = o.tokens(y)
        if b["pos"] is not None:
            t = o.add_const(t, b["pos"])
        t = o.add(t, o.xca(b["norm_xca"](t), b["qkv"], b["proj"], b["temperature"], b["heads"]))
        t = b["fc2"](b["fc1"](b["norm"](t)))
        t = o.untokens(t, (B, H, W, C))
        return o.add(x, t)

    def _up(self, x, skip, p):
        o = self.ops
        x = o.instance_norm(p["deconv"](x), act="leaky")
        x = o.cat([x, skip])
        y = o.instance_norm(p["c1"](x), act="relu")
        y = o.instance_norm(p["c2"](y))
        return o.act(o.add(x, y), "relu")

    def features(self, x):
        x = self.stem_ln(self.stem(x))
        feats = []
        for s in range(4):
            if s:
                norm, down = self.downs[s]
                x = down(norm(x))
            for kind, b in self.stages[s]:
                x = self._conv_block(x, b) if kind == "conv" else self._sdta(x, b)
            feats.append(x)
        x4, x8, x16, x32 = feats
        x16 = self._up(x32, x16, self.up32)
        x8 = self._up(x16, x8, self.up16)
        x4 = self._up(x8, x4, self.up8)
        return [self.conv4(x4), x8, x16, x32]

    # ------------------------------------------------------------------ cost filtering
    def _gate(self, cv, feat, att):
        return self.ops.broadcast_d(att[1](att[0](feat)), cv)

    def cost_filter(self, vol, fl):
        o = self.ops
        x = self.cfa[1](self.cfa[0](vol))
        x = self._gate(x, fl[0], self.cfa_att)
        c1 = x
        for layer in self.fa8:
            c1 = layer(c1)
        c1 = self._gate(c1, fl[1], self.fa8_att)
        c2 = c1
        for layer in self.fa16:
            c2 = layer(c2)
        c3 = c2
        for layer in self.c3:
            c3 = layer(c3)
        c3 = self._gate(c3, fl[3], self.fa32_att)
        y = o.add(self.p32_up(c3), c2)
        y = self._gate(y, fl[2], self.p32_att)
        for layer in self.p32:
            y = layer(y)
        c2 = y
        y = o.add(self.p16_up(c2), c1)
        y = self.p16_a(y)
        y = self._gate(y, fl[1], self.p16_att)
        for layer in self.p16_b:
            y = layer(y)
        conv = self.c1_up(y)
        a = self.p8_patch(conv)
        self.taps.put("cf_patch", a)
        a = o.disparity_attention(a, self.p8_attn, heads=4)
        self.taps.put("cf_attn", a)
        a = o.trilinear_x4(a)
        self.taps.put("cf_tri", a)
        y = o.add(a, x)
        y = self.p8_a(y)
        r = self.p8_res[1](self.p8_res[0](y))
        return o.add(r, y, act="relu")

    # ------------------------------------------------------------------ refinement
    def update(self, net, inp, corr, disp, att):
        o, e, g = self.ops, self.enc, self.gru
        t = self.taps
        cor = e["c2"](e["c1"](corr))
        d = e["d2"](e["d1"](disp))
        motion = o.cat([inp, e["out"](o.cat([cor, d])), disp])
        t.put("upd_motion", motion)
        x = g["c0"](motion)
        hx = g["c1"](o.cat([x, net]))
        hs = []
        for kind in ("small", "large"):
            p = g[kind]
            z, r = p["z"](hx), p["r"](hx)
            q = p["q"](o.cat([o.mul(r, net), x]))
            hs.append(o.add(net, o.mul(z, o.sub(q, net))))
        net = o.add(hs[1], o.mul(att, o.sub(hs[0], hs[1])))
        t.put("upd_gru", net)
        h = self.dhead
        y = h["c0"](net)
        for k in ("b2", "b3"):
            y = o.add(y, h[k]["fc2"](h[k]["fc1"](h[k]["dw"](y))))
        delta = h["c4"](y)
        mask = self.mask[1](self.mask[0](net))
        return net, mask, delta

    # ------------------------------------------------------------------ forward
    def __call__(self, left, right, taps: Taps | None = None):
        """Normalised [1, H, W, 3] channels-last images on the backend -> disparity [1, H, W] (fp32 torch)."""
        o, cfg = self.ops, self.cfg
        taps = taps or Taps()
        self.taps = taps
        taps.start()
        feats = self.features(o.cat_batch([left, right]))
        for name, f in zip(("feat_x4", "feat_x8", "feat_x16", "feat_x32"), feats):
            taps.put(name, f)
        fl = [o.take_batch(f, 0) for f in feats]
        fr0 = o.take_batch(feats[0], 1)
        stem2 = o.instance_norm(self.stem2_b(o.instance_norm(self.stem2_a(left), act="leaky")), act="relu")
        shift = 1 if "gwc_shift" in self.controls else 0
        vol = o.cost_volume(fl[0], fr0, self.proj_cmb(fl[0]), self.proj_cmb(fr0), cfg.disp4, cfg.cv_group,
                            "no_normalize" not in self.controls, shift)
        taps.put("volume", vol)
        geo = self.cost_filter(vol, fl)
        logits = self.classifier(geo)
        taps.put("logits", logits)
        _, disp = o.soft_argmin(logits)
        taps.put("init_disp", disp)
        ctx = o.context_input(fl[0])
        net = o.act(self.cnet_net(ctx), "tanh")
        inp = o.act(self.cnet_inp(ctx), "relu")
        inp = o.channel_attention(inp, *self.cam)
        att = o.spatial_attention(inp, self.sam)
        pyr = o.geo_init(geo, fl[0], fr0, cfg.corr_levels)
        disp = o.to_fp32(disp)
        mask = None
        for it in range(1, cfg.iters + 1):
            corr = o.geo_lookup(pyr, disp, cfg.corr_radius)
            taps.put("upd_lookup", corr)
            net, mask, delta = self.update(net, inp, corr, disp, att)
            disp = o.add_fp32(disp, delta)
            taps.put(f"disp_q_it{it}", disp)
        x = o.cat([self.spx2_up(mask), stem2])
        w = o.softmax(self.spx(self.spx2_conv(x)), dim=-1)
        out = o.context_upsample(o.scale(disp, 4.0), w)
        taps.put("disp", out)
        return out
