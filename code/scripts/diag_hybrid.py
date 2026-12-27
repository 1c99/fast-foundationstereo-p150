"""Split-backend diagnosis of the device's excess disparity error (diagnostic only; nothing here is scored).

The network is cut where the refinement starts. "front" is the backbone, the volumes, the cost filtering, the
soft-argmin and the context branch; it hands the refinement eight tensors (geo, fl0, fr0, disp0, net0, inp, att,
stem2). "refine" is the lookup pyramid, the 8 update iterations and the learned upsampling. Each half runs on the
device (TTOps, accurate profile) or on the host in fp32 (TorchOps, which matches the TAO fp32 reference to fp32
rounding), and single front tensors can be swapped between the two, so the half and the tensor that carry the
device's excess error show up directly.

    python diag_hybrid.py cpu-front  OUT scene ...      # host only: fp32 front tensors -> OUT/<scene>.cpu_front.pt
    flock ~/.p150.lock python diag_hybrid.py device OUT scene ...   # device runs; reads the cpu fronts
    python diag_hybrid.py cpu-refine OUT scene ...      # host only: fp32 / emulated refines on mixed fronts
    python diag_hybrid.py report OUT scene ... --box y0 y1 x0 x1   # distances of every variant, JSON

FFS_CKPT and FFS_ETH3D as for the other scripts; FFS_CODE is the code/ dir of the port checkout to import.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE = Path(os.environ.get("FFS_CODE", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(CODE / "scripts"), str(CODE)]

import eth3d  # noqa: E402
from tt_ffs import weights  # noqa: E402
from tt_ffs.config import DEFAULT as CFG  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402
from tt_ffs.model import FFSNetwork, Taps  # noqa: E402
from tt_ffs.reference.torch_ops import TorchOps  # noqa: E402

KEYS = ("geo", "fl0", "fr0", "disp0", "net0", "inp", "att", "stem2")
GROUPS = {"geo": ("geo",), "feat": ("fl0", "fr0"), "disp0": ("disp0",), "ctx": ("net0", "inp", "att"),
          "att": ("att",), "net0": ("net0",), "inp": ("inp",), "stem2": ("stem2",)}


def front(m, o, left, right):
    """FFSNetwork.__call__ up to the refinement loop, op for op."""
    m.taps = Taps()
    feats = m.features(o.cat_batch([left, right]))
    fl = [o.take_batch(f, 0) for f in feats]
    fr0 = o.take_batch(feats[0], 1)
    stem2 = o.instance_norm(m.stem2_b(o.instance_norm(m.stem2_a(left), act="leaky")), act="relu")
    vol = o.cost_volume(fl[0], fr0, m.proj_cmb(fl[0]), m.proj_cmb(fr0), CFG.disp4, CFG.cv_group, True, 0)
    geo = m.cost_filter(vol, fl)
    logits = m.classifier(geo)
    _, disp = o.soft_argmin(logits)
    ctx = o.context_input(fl[0])
    net = o.act(m.cnet_net(ctx), "tanh")
    inp = o.act(m.cnet_inp(ctx), "relu")
    inp = o.channel_attention(inp, *m.cam)
    att = o.spatial_attention(inp, m.sam)
    return {"geo": geo, "fl0": fl[0], "fr0": fr0, "disp0": disp, "net0": net, "inp": inp, "att": att, "stem2": stem2}


def refine(m, o, s, hooks=None):
    """FFSNetwork.__call__ from the lookup pyramid on. `hooks` (host emulation only) may round the pyramid or the
    update block's inputs. Returns the full-resolution disparity and the 1/4 disparity after every iteration."""
    hooks = hooks or {}
    m.taps = Taps()
    pyr = o.geo_init(s["geo"], s["fl0"], s["fr0"], CFG.corr_levels)
    if "pyr" in hooks:
        pyr = hooks["pyr"](pyr)
    disp = o.to_fp32(s["disp0"])
    net, inp, att = s["net0"], s["inp"], s["att"]
    its = []
    for _ in range(CFG.iters):
        corr = o.geo_lookup(pyr, disp, CFG.corr_radius)
        if "update" in hooks:
            net, mask, delta = hooks["update"](net, inp, corr, disp, att)
        else:
            net, mask, delta = m.update(net, inp, corr, disp, att)
        disp = o.add_fp32(disp, delta)
        its.append(o.download(disp).clone())
    x = o.cat([m.spx2_up(mask), s["stem2"]])
    w = o.softmax(m.spx(m.spx2_conv(x)), dim=-1)
    out = o.context_upsample(o.scale(disp, 4.0), w)
    return o.download(out).clone(), its


def scene_inputs(name):
    sc = eth3d.load(name)
    left, right, win = prepare(sc.left, sc.right, CFG.height, CFG.width)
    return left.permute(0, 2, 3, 1).contiguous(), right.permute(0, 2, 3, 1).contiguous(), win


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


# ---------------------------------------------------------------------------------------------------- phases
def cmd_cpu_front(a):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    o = TorchOps()
    m = FFSNetwork(sd, o, CFG)
    for name in a.scenes:
        left, right, win = scene_inputs(name)
        t0 = time.time()
        with torch.no_grad():
            f = front(m, o, left, right)
            disp, its = refine(m, o, f)
        save(a.out / f"{name}.cpu_front.pt", {k: v.float().clone() for k, v in f.items()})
        save(a.out / f"{name}.run.cpu_full.pt", {"disp": disp, "its": its})
        print(f"cpu-front {name} {time.time() - t0:.1f}s", flush=True)


def _to_device(o, t: torch.Tensor, key: str):
    """A host front tensor in the layout the device ops take: bf16 tiles, fp32 for the soft-argmin disparity, the
    filtered volume with its channels zero-padded to 32 as the conv3d output keeps them."""
    import ttnn
    from tt_ffs.tt.ops import DT, pad32

    shape = tuple(t.shape)
    if key == "disp0":
        return o.upload(t, ttnn.float32)
    if key == "geo":
        c = shape[-1]
        p = torch.zeros(*shape[:-1], pad32(c))
        p[..., :c] = t
        return DT(o._tile(p.reshape(1, 1, -1, pad32(c)), ttnn.bfloat16), shape)
    return o.upload(t)


def _probe_ops(dev):
    """Device elementwise ops of the refinement against fp32 torch on the same bf16 inputs, next to the error a
    bf16 rounding of the exact output already has."""
    import ttnn

    g = torch.Generator().manual_seed(0)
    x = (torch.rand(1, 1, 32 * 256, 64, generator=g) * 16 - 8).bfloat16().float()
    rows = {}
    for name, f_dev, f_ref in (
            ("tanh", lambda t: ttnn.tanh(t), torch.tanh),
            ("sigmoid", lambda t: ttnn.sigmoid(t), torch.sigmoid),
            ("gelu", lambda t: ttnn.gelu(t, fast_and_approximate_mode=False), torch.nn.functional.gelu),
            ("relu", lambda t: ttnn.relu(t), torch.relu)):
        t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        y = ttnn.to_torch(f_dev(t)).float()
        ref = f_ref(x.double()).float()
        e_dev, e_bf = (y - ref).abs(), (ref.bfloat16().float() - ref).abs()
        rows[name] = {"dev_max_abs": float(e_dev.max()), "dev_rms": float(e_dev.pow(2).mean().sqrt()),
                      "bf16_round_max_abs": float(e_bf.max()), "bf16_round_rms": float(e_bf.pow(2).mean().sqrt()),
                      "dev_mean_signed": float((y - ref).mean())}
    # matmul fidelity: bf16 x bf16 operands, fp32 accumulation and output, against the exact product of the same
    # bf16 values; the error relative to the output's rms, next to a bf16 rounding of the exact output
    a_ = (torch.randn(1, 1, 1024, 512, generator=g)).bfloat16().float()
    b_ = (torch.randn(1, 1, 512, 512, generator=g) / 512 ** 0.5).bfloat16().float()
    exact = (a_.double() @ b_.double())
    scale = float(exact.pow(2).mean().sqrt())
    ta = ttnn.from_torch(a_, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(b_, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    rows["matmul_bf16_round"] = {"rel_rms": float((exact.float().bfloat16().double() - exact).pow(2).mean().sqrt()) / scale}
    for fid in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
        kcfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                      math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
        y = ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=kcfg, dtype=ttnn.float32)).double()
        e = y - exact
        rows[f"matmul_{fid}"] = {"rel_rms": float(e.pow(2).mean().sqrt()) / scale,
                                 "rel_mean_signed": float(e.mean()) / scale,
                                 "pcc_dist": float(1 - torch.corrcoef(torch.stack([y.ravel(), exact.ravel()]))[0, 1])}
    return rows


def cmd_device(a):
    import ttnn  # noqa: F401
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    with open_device() as dev:
        o = TTOps(dev, "accurate")
        m = FFSNetwork(sd, o, CFG)
        save(a.out / "op_probe.pt", _probe_ops(dev))
        for name in a.scenes:
            t0 = time.time()
            left, right, win = scene_inputs(name)
            taps = Taps(want=True)
            full = m(o.upload(left), o.upload(right), taps)
            save(a.out / f"{name}.run.dev_full.pt", {"disp": o.download(full).clone(),
                                                       "its": [o.download(taps.out[f"disp_q_it{i}"]).clone()
                                                               for i in (1, 4, 8)]})
            f = front(m, o, o.upload(left), o.upload(right))
            fd = {k: o.download(v).float().clone() for k, v in f.items()}
            save(a.out / f"{name}.dev_front.pt", fd)
            disp, its = refine(m, o, f)
            save(a.out / f"{name}.run.devF_devR.pt", {"disp": disp, "its": its})
            fc = torch.load(a.out / f"{name}.cpu_front.pt")
            runs = {"cpuF_devR": {}}
            for g, keys in GROUPS.items():
                runs[f"cpuF+dev_{g}_devR"] = {k: k in keys for k in KEYS}
            runs["cpuF_devR"] = {k: False for k in KEYS}
            for tag, use_dev in runs.items():
                s = {k: (f[k] if use_dev[k] else _to_device(o, fc[k], k)) for k in KEYS}
                disp, its = refine(m, o, s)
                save(a.out / f"{name}.run.{tag}.pt", {"disp": disp, "its": its})
            print(f"device {name} {time.time() - t0:.1f}s", flush=True)


def _bf16(t):
    return t.bfloat16().float()


def cmd_cpu_refine(a):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    o = TorchOps()
    m = FFSNetwork(sd, o, CFG)
    ob = TorchOps(torch.bfloat16)
    mb = FFSNetwork(sd, ob, CFG)

    def pyr_bf16(which):
        def f(p):
            p = dict(p)
            if "corr" in which:
                p["corr"] = [_bf16(c) for c in p["corr"]]
            if "geo1" in which:
                p["geo"] = [p["geo"][0]] + [_bf16(g) for g in p["geo"][1:]]
            return p
        return f

    def update_bf16(net, inp, corr, disp, att):
        """The update block in bf16 on the host, its inputs cast to bf16 as the TAO bf16 reference does."""
        mb.taps = Taps()
        b = lambda t: t.bfloat16()
        n, mk, dl = mb.update(b(net), b(inp), b(corr), b(disp), b(att))
        return n.float(), mk.float(), dl.float()

    for name in a.scenes:
        t0 = time.time()
        fc = torch.load(a.out / f"{name}.cpu_front.pt")
        variants = {"cpuF_cpuR_pyr_corr_bf16": (fc, {"pyr": pyr_bf16({"corr"})}),
                    "cpuF_cpuR_pyr_corr_geo1_bf16": (fc, {"pyr": pyr_bf16({"corr", "geo1"})}),
                    "cpuF_cpuR_update_bf16": (fc, {"update": update_bf16}),
                    "cpuF_cpuR_update_bf16_pyr_bf16": (fc, {"update": update_bf16, "pyr": pyr_bf16({"corr", "geo1"})}),
                    "cpuF_bf16round_cpuR": ({k: (v if k == "disp0" else _bf16(v)) for k, v in fc.items()}, None)}
        fdp = a.out / f"{name}.dev_front.pt"
        if fdp.is_file():
            fd = torch.load(fdp)
            variants["devF_cpuR"] = ({k: fd[k] for k in KEYS}, None)
            variants["devF_cpuR_update_bf16"] = ({k: fd[k] for k in KEYS}, {"update": update_bf16})
            for g, keys in GROUPS.items():
                variants[f"cpuF+dev_{g}_cpuR"] = ({k: (fd[k] if k in keys else fc[k]) for k in KEYS}, None)
        for tag, (s, hooks) in variants.items():
            if (a.out / f"{name}.run.{tag}.pt").is_file():
                continue
            with torch.no_grad():
                disp, its = refine(m, o, s, hooks)
            save(a.out / f"{name}.run.{tag}.pt", {"disp": disp, "its": its})
        print(f"cpu-refine {name} {time.time() - t0:.1f}s", flush=True)


def _d(x: np.ndarray, r: np.ndarray) -> float:
    a, b = x.astype(np.float64).ravel(), r.astype(np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return 1.0 - float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))


def cmd_report(a):
    out = {}
    probe = a.out / "op_probe.pt"
    if probe.is_file():
        out["op_probe"] = torch.load(probe)
    for name in a.scenes:
        _, _, win = scene_inputs(name)
        ref = torch.load(a.out / f"{name}.run.cpu_full.pt")
        r = ref["disp"].reshape(CFG.height, CFG.width).numpy()[:win.h, :win.w]
        rows = {}
        for p in sorted(a.out.glob(f"{name}.run.*.pt")):
            tag = p.name[len(name) + 5:-3]
            run = torch.load(p)
            x = run["disp"].reshape(CFG.height, CFG.width).numpy()[:win.h, :win.w]
            e = x - r
            row = {"d_pcc": _d(x, r), "rmse": float(np.sqrt((e * e).mean())), "n_gt3": int((np.abs(e) > 3).sum()),
                   "n_gt1": int((np.abs(e) > 1).sum())}
            if a.box:
                y0, y1, x0, x1 = a.box
                row["box_mean_err"] = float(e[y0:y1 + 1, x0:x1 + 1].mean())
                q = (slice(y0 // 4, y1 // 4 + 1), slice(x0 // 4, x1 // 4 + 1))
                ri = ref["its"]
                its = run["its"]
                idx = range(len(its)) if len(its) == len(ri) else None
                if idx is not None:
                    row["box_q_mean_err_per_it"] = [float((its[i].reshape(CFG.h4, CFG.w4)[q]
                                                          - ri[i].reshape(CFG.h4, CFG.w4)[q]).mean()) for i in idx]
            rows[tag] = row
        out[name] = rows
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cpu-front", "device", "cpu-refine", "report"])
    ap.add_argument("out", type=Path)
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--box", nargs=4, type=int)
    a = ap.parse_args()
    {"cpu-front": cmd_cpu_front, "device": cmd_device, "cpu-refine": cmd_cpu_refine, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
