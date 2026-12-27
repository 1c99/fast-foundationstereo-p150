"""Every TTOps op against TorchOps on random inputs of the network's real shapes, on the p150.

    flock ~/.p150.lock python code/scripts/op_probe.py [name-substring ...] [--json out.json]

Prints PCC, max |error| / max |ref| and the device time of the second call for each case; a case that raises is
reported with its error and the probe goes on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_ffs.reference.torch_ops import TorchOps  # noqa: E402
from tt_ffs.metrics import pcc  # noqa: E402
from tt_ffs.tt.profiles import DEFAULT_PROFILE  # noqa: E402

g = torch.Generator().manual_seed(0)


def rn(*s, scale=1.0):
    return torch.randn(*s, generator=g) * scale


def cases():
    """(name, build(ops) -> callable(*inputs), inputs)"""
    C = []
    w = lambda *s: rn(*s, scale=1.0 / max(1, (s[1] * (s[2] if len(s) > 2 else 1) * (s[3] if len(s) > 3 else 1))) ** 0.5)
    C.append(("conv2d stem k4s4 3->48", lambda o: o.conv2d(w(48, 3, 4, 4), rn(48), 4), [rn(2, 480, 640, 3)]))
    C.append(("conv2d dw3 48 @120x160", lambda o: o.conv2d(w(48, 1, 3, 3), rn(48), 1, 1, 48), [rn(2, 120, 160, 48)]))
    C.append(("conv2d dw5 96 @60x80", lambda o: o.conv2d(w(96, 1, 5, 5), rn(96), 1, 2, 96), [rn(2, 60, 80, 96)]))
    C.append(("conv2d dw7 160 @30x40", lambda o: o.conv2d(w(160, 1, 7, 7), rn(160), 1, 3, 160), [rn(2, 30, 40, 160)]))
    C.append(("conv2d dw9 304 @15x20", lambda o: o.conv2d(w(304, 1, 9, 9), rn(304), 1, 4, 304), [rn(2, 15, 20, 304)]))
    C.append(("conv2d k2s2 48->96", lambda o: o.conv2d(w(96, 48, 2, 2), rn(96), 2), [rn(2, 120, 160, 48)]))
    C.append(("conv2d 3x3 320->320 @30x40", lambda o: o.conv2d(w(320, 320, 3, 3), None, 1, 1), [rn(2, 30, 40, 320)]))
    C.append(("conv2d 3x3 224->60 @120x160", lambda o: o.conv2d(w(60, 224, 3, 3), rn(60), 1, 1), [rn(1, 120, 160, 224)]))
    C.append(("conv2d 7x7 2->1 sigmoid", lambda o: o.conv2d(w(1, 2, 7, 7), None, 1, 3, act="sigmoid"), [rn(1, 120, 160, 2)]))
    C.append(("conv2d 7x7 1->16 relu", lambda o: o.conv2d(w(16, 1, 7, 7), rn(16), 1, 3, act="relu"), [rn(1, 120, 160, 1)]))
    C.append(("conv2d 3x3 s2 3->12", lambda o: o.conv2d(w(12, 3, 3, 3), None, 2, 1), [rn(1, 480, 640, 3)]))
    C.append(("conv2d 3x3 28->24 @240x320", lambda o: o.conv2d(w(24, 28, 3, 3), None, 1, 1, act="leaky"), [rn(1, 240, 320, 28)]))
    C.append(("conv2d 1x1 522->56 relu", lambda o: o.conv2d(w(56, 522, 1, 1), rn(56), act="relu"), [rn(1, 120, 160, 522)]))
    C.append(("deconv2d 304->160", lambda o: o.deconv2d(w(304, 160, 4, 4), None), [rn(2, 15, 20, 304)]))
    C.append(("deconv2d 24->9 @240x320", lambda o: o.deconv2d(w(24, 9, 4, 4), rn(9)), [rn(1, 240, 320, 24)]))
    C.append(("deconv2d 16->12 leaky", lambda o: o.deconv2d(w(16, 12, 4, 4), None, act="leaky"), [rn(1, 120, 160, 16)]))
    C.append(("linear 48->192 gelu", lambda o: o.linear(w(192, 48), rn(192), "gelu"), [rn(2, 120, 160, 48)]))
    C.append(("layernorm 48", lambda o: o.layernorm(rn(48), rn(48), 1e-6), [rn(2, 120, 160, 48)]))
    C.append(("layernorm 304", lambda o: o.layernorm(rn(304), rn(304), 1e-6), [rn(2, 15, 20, 304)]))
    C.append(("instance_norm leaky 160", lambda o: (lambda x: o.instance_norm(x, act="leaky")), [rn(2, 30, 40, 160) * 3 + 1]))
    C.append(("conv3d 32->28 k3 @48x120x160", lambda o: o.conv3d(w(28, 32, 3, 3, 3), rn(28), 1, 1, "leaky"),
              [rn(1, 48, 120, 160, 32)]))
    C.append(("conv3d 28->28 k3 s2", lambda o: o.conv3d(w(28, 28, 3, 3, 3), rn(28), 2, 1, "leaky"), [rn(1, 48, 120, 160, 28)]))
    C.append(("conv3d 28->56 (1,3,3)", lambda o: o.conv3d(w(56, 28, 1, 3, 3), rn(56), 1, (0, 1, 1), "relu"), [rn(1, 24, 60, 80, 28)]))
    C.append(("conv3d 56->56 (17,1,1)", lambda o: o.conv3d(w(56, 56, 17, 1, 1), rn(56), 1, (8, 0, 0), "relu"), [rn(1, 24, 60, 80, 56)]))
    C.append(("conv3d 168->168 (17,1,1)", lambda o: o.conv3d(w(168, 168, 17, 1, 1), rn(168), 1, (8, 0, 0), "relu"), [rn(1, 6, 15, 20, 168)]))
    C.append(("conv3d 28->28 k4 s4", lambda o: o.conv3d(w(28, 28, 4, 4, 4), rn(28), 4, 0), [rn(1, 48, 120, 160, 28)]))
    C.append(("conv3d 28->1 classifier", lambda o: o.conv3d(w(1, 28, 3, 3, 3), rn(1), 1, 1), [rn(1, 48, 120, 160, 28)]))
    C.append(("deconv3d 56->28 k4", lambda o: o.deconv3d(w(56, 28, 4, 4, 4), rn(28), 2, 1, 0, "leaky"), [rn(1, 24, 60, 80, 56)]))
    C.append(("deconv3d 168->112 k3 op1", lambda o: o.deconv3d(w(168, 112, 3, 3, 3), rn(112), 2, 1, 1, "leaky"),
              [rn(1, 6, 15, 20, 168)]))
    C.append(("broadcast_d", lambda o: o.broadcast_d, [rn(1, 120, 160, 28), rn(1, 48, 120, 160, 28)]))
    C.append(("xca 96 x 4800", lambda o: (lambda x, a=o.linear(w(288, 96), rn(288)), b=o.linear(w(96, 96), rn(96)):
                                         o.xca(x, a, b, torch.rand(8, 1, 1) + 0.5, 8)), [rn(2, 4800, 96)]))
    C.append(("gwc_volume", lambda o: (lambda a, b: o.gwc_volume(a, b, 48, 8, True, 0)), [rn(1, 120, 160, 224), rn(1, 120, 160, 224)]))
    C.append(("concat_volume", lambda o: (lambda a, b: o.concat_volume(a, b, 48)), [rn(1, 120, 160, 12), rn(1, 120, 160, 12)]))
    C.append(("trilinear_x4", lambda o: o.trilinear_x4, [rn(1, 12, 30, 40, 28)]))
    def dattn(o):
        raw = {f"{n}_{k}": (w(28, 28) if k == "w" else rn(28) * 0.1) for n in ("q", "k", "v", "out") for k in "wb"}
        raw.update(fc1_w=w(112, 28), fc1_b=rn(112) * 0.1, fc2_w=w(28, 112), fc2_b=rn(28) * 0.1,
                   norm1_w=rn(28) * 0.1 + 1, norm1_b=rn(28) * 0.1, norm2_w=rn(28) * 0.1 + 1, norm2_b=rn(28) * 0.1)
        from tt_ffs.model import sinusoid_positions
        raw["pos"] = sinusoid_positions(28, 12)
        p = o.attention_params(raw)
        return lambda x: o.disparity_attention(x, p, 4)
    C.append(("disparity_attention", dattn, [rn(1, 12, 30, 40, 28)]))
    C.append(("soft_argmin", lambda o: (lambda x: o.soft_argmin(x)[1]), [rn(1, 48, 120, 160, 1) * 5]))
    C.append(("channel_attention", lambda o: (lambda x, a=o.conv2d(w(8, 48, 1, 1), None, act="relu"),
                                              b=o.conv2d(w(48, 8, 1, 1), None): o.channel_attention(x, a, b)),
              [rn(1, 120, 160, 48)]))
    C.append(("spatial_attention", lambda o: (lambda x, c=o.conv2d(w(1, 2, 7, 7), None, 1, 3, act="sigmoid"):
                                              o.spatial_attention(x, c)), [rn(1, 120, 160, 48)]))
    C.append(("context_upsample", lambda o: (lambda d, ww: o.context_upsample(d, o.softmax(ww))),
              [rn(1, 120, 160, 1) * 20 + 40, rn(1, 480, 640, 9)]))

    def geo(o):
        def run(v, l, r, d):
            pyr = o.geo_init(v, l, r, 2)
            return o.geo_lookup(pyr, o.to_fp32(d), 4)
        return run
    C.append(("geo_init+lookup", geo, [rn(1, 48, 120, 160, 28), rn(1, 120, 160, 224), rn(1, 120, 160, 224),
                                       torch.rand(1, 120, 160, 1, generator=g) * 40]))
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    a = ap.parse_args()
    import ttnn

    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    host = TorchOps()
    rows = []
    with open_device() as dev:
        tt = TTOps(dev, a.profile)
        for name, build, inputs in cases():
            if a.only and not any(s in name for s in a.only):
                continue
            row = {"case": name}
            print("START", name, flush=True)
            try:
                g.manual_seed(1234)
                ref = build(host)(*inputs)
                g.manual_seed(1234)
                f = build(tt)
                dins = [tt.upload(x) for x in inputs]
                out = f(*dins)
                got = tt.download(out)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                f(*dins)
                ttnn.synchronize_device(dev)
                row["ms"] = (time.perf_counter() - t0) * 1e3
                ref = ref.reshape(got.shape)
                row["pcc"] = pcc(got, ref)
                row["rel_max"] = float((got - ref).abs().max() / ref.abs().max())
                row["host_calls"] = dict(tt.host_calls)
                tt.host_calls.clear()
            except Exception as e:  # noqa: BLE001 -- a probe reports every case
                row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
                traceback.print_exc(limit=2)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
