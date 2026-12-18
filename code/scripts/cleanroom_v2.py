"""The v2 gate run (docs/GATES_PREREG.md): device outputs of every profile and split, negative controls, scoring.

    python code/scripts/cleanroom_v2.py device [--profile P ...]   # under ~/.p150.lock
    python code/scripts/cleanroom_v2.py controls                   # under ~/.p150.lock, accurate, gate split
    python code/scripts/cleanroom_v2.py score

Device tensors go to eval/cache/v2/device/ (not committed). Verdicts and side checks go to
packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "code")]

import eth3d  # noqa: E402
from tt_ffs import metrics, weights  # noqa: E402
from tt_ffs._vendor.tt_med_common import gates_v2, refmanifest  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402
from tt_ffs.model import FFSNetwork, Taps  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "v2"
DEVICE = CACHE / "device"
MANIFEST = ROOT / "eval" / "v2" / "reference_manifest.v2.json"
META = ROOT / "eval" / "v2" / "refs_meta.json"
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"
STAGES = tuple(metrics.STAGE_ROWS) + ("disp",)
PROFILES = ("accurate", "fast")
CONTROLS = {"N1_swap_left_right": frozenset(), "N2_gwc_shift_1px": frozenset({"gwc_shift"}),
            "N3_gwc_no_normalize": frozenset({"no_normalize"})}


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def device_path(tag: str, split: str, stage: str) -> Path:
    return DEVICE / f"{tag}.{split}.{stage}.safetensors"


def run_split(model, ops, split: str, swap: bool = False) -> tuple[dict, dict, list]:
    """Every stage tap of every scene of `split` in the reference layout, the ground-truth rows, and the wall time
    of each forward."""
    stacks = {s: [] for s in STAGES}
    gt_rows, secs = {}, []
    for name in eth3d.SPLITS[split]:
        sc = eth3d.load(name)
        left, right, win = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
        if swap:
            left, right = right, left
        taps = Taps(want=True)
        t0 = time.perf_counter()
        model(ops.upload(left.permute(0, 2, 3, 1)), ops.upload(right.permute(0, 2, 3, 1)), taps)
        ops.sync()
        secs.append(time.perf_counter() - t0)
        for s in STAGES:
            stacks[s].append(metrics.to_ref_layout(s, ops.download(taps.out[s])))
        d = stacks["disp"][-1][0, 0, :win.h, :win.w].numpy()
        sl = (slice(win.y0, win.y0 + win.h), slice(win.x0, win.x0 + win.w))
        gt_rows[name] = metrics.ground_truth_rows(d, sc.gt[sl], sc.nocc[sl])
        print(f"{split} {name} {secs[-1]:.3f}s", flush=True)
    return {s: torch.cat(v) for s, v in stacks.items()}, gt_rows, secs


def _save(tag: str, split: str, outs: dict):
    for s, t in outs.items():
        p = device_path(tag, split, s)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"out": t.contiguous()}, str(p))


def cmd_device(a):
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    record = {"commit": _git("rev-parse", "HEAD"), "date": dt.datetime.now().isoformat(timespec="seconds"),
              "profiles": {}}
    with open_device() as dev:
        for profile in a.profile or PROFILES:
            ops = TTOps(dev, profile)
            model = FFSNetwork(sd, ops, DEFAULT)
            rec = {"host_ops": [], "splits": {}}
            for split in eth3d.SPLITS:
                outs, gt, secs = run_split(model, ops, split)
                _save(profile, split, outs)
                rec["splits"][split] = {"ground_truth": gt, "eager_s": secs}
            rec["host_ops"] = sorted(ops.host_calls)
            record["profiles"][profile] = rec
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / f"device_run.{'_'.join(a.profile or PROFILES)}.json").write_text(json.dumps(record, indent=1) + "\n")


def cmd_controls(a):
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    record = {"commit": _git("rev-parse", "HEAD"), "profile": "accurate", "split": "gate", "controls": {}}
    with open_device() as dev:
        for name, flags in CONTROLS.items():
            ops = TTOps(dev, "accurate")
            model = FFSNetwork(sd, ops, DEFAULT, controls=flags)
            outs, gt, _ = run_split(model, ops, "gate", swap=name.startswith("N1"))
            _save(name, "gate", {"disp": outs["disp"]})
            record["controls"][name] = {"ground_truth": gt}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "controls_run.json").write_text(json.dumps(record, indent=1) + "\n")


def _metric_rows(stage: str, x: torch.Tensor, ref: torch.Tensor, valid) -> dict[str, float]:
    if stage == "disp":
        return metrics.disparity_rows(x, ref, valid)
    return {metrics.STAGE_ROWS[stage]: metrics.pcc(x, ref)}


def cmd_score(a):
    doc = json.loads(MANIFEST.read_text())
    meta = json.loads(META.read_text())
    problems = refmanifest.verify(doc, ROOT)
    rows, results = [], []

    def ref_tensor(role, split, stage):
        return load_file(str(CACHE / f"{split}.{role}.{stage}.safetensors"))["out"]

    def score(tag, split, stages, profile_label):
        valid = metrics.valid_mask([(w[2], w[3]) for w in meta[split]["windows"]],
                                   (len(meta[split]["windows"]), 1, DEFAULT.height, DEFAULT.width))
        for stage in stages:
            fp32, bf16 = ref_tensor("fp32", split, stage), ref_tensor("bf16", split, stage)
            p = device_path(tag, split, stage)
            dev = load_file(str(p))["out"] if p.is_file() else None
            e = _metric_rows(stage, bf16, fp32, valid)
            d = _metric_rows(stage, dev, fp32, valid) if dev is not None else {k: None for k in e}
            for metric in e:
                row = gates_v2.Row(f"{profile_label}/{split}/{metric}", metric, d[metric], e[metric],
                                   refmanifest.ref_for(doc, ROOT, role="fp32", sample=stage, split=split),
                                   refmanifest.ref_for(doc, ROOT, role="bf16", sample=stage, split=split))
                r = gates_v2.evaluate(row)
                results.append(r)
                rows.append({"key": r.key, "metric": metric, "device": d[metric], "ref_bf16": e[metric],
                             "verdict": r.verdict, "type": r.type, "d_device": r.d_device, "e_ref": r.e_ref,
                             "bound": r.bound, "reason": r.reason})

    for profile in PROFILES:
        for split in eth3d.SPLITS:
            score(profile, split, STAGES, profile)
    gated = list(results)
    controls = {}
    for name in CONTROLS:
        start = len(results)
        score(name, "gate", ("disp",), f"control:{name}")
        verdicts = [r.verdict for r in results[start:]]
        controls[name] = {"s5_verdict": gates_v2.port_verdict(results[start:]), "rows": verdicts,
                          "fails_as_required": gates_v2.port_verdict(results[start:]) == gates_v2.FAIL}
    del results[len(gated):]
    out = {"schema": "fast-foundationstereo-p150/cleanroom-v2", "prereg": "docs/GATES_PREREG.md",
           "manifest_problems": problems, "port_verdict": gates_v2.port_verdict(gated),
           "profile_verdicts": {p: gates_v2.port_verdict([r for r in gated if r.key.startswith(p + "/")])
                                for p in PROFILES},
           "gate_split_verdicts": {p: gates_v2.port_verdict([r for r in gated if r.key.startswith(f"{p}/gate/")])
                                   for p in PROFILES},
           "controls": controls, "rows": rows}
    gs = out["gate_split_verdicts"]
    out["default_profile"] = "fast" if gs["fast"] == gates_v2.PASS else "accurate"
    if not all(c["fails_as_required"] for c in controls.values()) and out["port_verdict"] == gates_v2.PASS:
        out["port_verdict_note"] = "a negative control passed; the port verdict is not PASS"
        out["port_verdict"] = gates_v2.INCONCLUSIVE
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        if not r["key"].startswith("control"):
            print(f"{r['verdict']:12s} {r['key']:40s} dev {r['device']} bf16 {r['ref_bf16']} bound {r['bound']}")
    print("controls", json.dumps(controls))
    print("port", out["port_verdict"], out["profile_verdicts"], "default", out["default_profile"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("device")
    d.add_argument("--profile", action="append", choices=PROFILES)
    sub.add_parser("controls")
    sub.add_parser("score")
    a = ap.parse_args()
    {"device": cmd_device, "controls": cmd_controls, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
