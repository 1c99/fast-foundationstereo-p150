"""The pre-registered fresh-sample run of the split-precision `accurate` front (docs/PREREG_PRECISION_2026-12-25.md).

    python prereg_precision.py refs   OUT [--split fresh|gate --limit N]       # CPU, canonical env, under ~/.ram.lock
    python prereg_precision.py device OUT TAG --profile P ... [--split S] [--trace] [--controls] [--hash-only]
                                                                              # under ~/.p150.lock
    python prereg_precision.py speed  OUT TAG                                 # under ~/.p150.lock
    python prereg_precision.py bounds OUT                                     # host: the fresh bounds from the refs alone
    python prereg_precision.py score  OUT --gate-root ROOT                    # host, under ~/.ram.lock

FFS_CODE is the code/ dir of the tree whose tt_ffs is imported (default: this script's tree), so the same script
runs the base and the new device code; FFS_CKPT and FFS_ETH3D as for the other scripts. TAG names the tree
("base" or "new"). The "fresh" split is eth3d.SCENES[2::3]; the frozen held-out split is never loaded. `--limit`
(a harness dry run) is refused on the fresh split. ROOT of `score` is a checkout whose eval/cache/v2 holds the
frozen gate references of eval/v2/reference_manifest.v2.json.

Everything goes under OUT: refs/ (fresh references and their manifest, paths relative to OUT), device/ (device
taps and one JSON per run), speed.<TAG>.<n>.json and results.json. Scoring uses gates_v2.evaluate unchanged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CODE = Path(os.environ.get("FFS_CODE", Path(__file__).resolve().parents[1])).resolve()
sys.path[:0] = [str(CODE / "scripts"), str(CODE)]

import eth3d  # noqa: E402
from tt_ffs import metrics  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402

PORT = "fast-foundationstereo-p150"
STAGES = tuple(metrics.STAGE_ROWS) + ("disp",)
FRESH = tuple(eth3d.SCENES[2::3])
SPLITS = {"gate": tuple(eth3d.SPLITS["gate"]), "fresh": FRESH}
CONTROLS = {"N1_swap_left_right": frozenset(), "N2_gwc_shift_1px": frozenset({"gwc_shift"}),
            "N3_gwc_no_normalize": frozenset({"no_normalize"})}
MIN_FREE_GB = 85                       # stop before writing below this (the run's stop line is 80 GB)
BASE_COMMIT = "e37f8c14cbe2a837b5d4a70b1898b1bb1f5594fc"          # the base tree (docs/PREREG_PRECISION_2026-12-25.md)
PREREG_COMMIT = "2316e409e87319b5ac279ced47b33b4daed26083"        # the new tree's device code is fixed here
assert len(FRESH) == 9 and not set(FRESH) & set(eth3d.SPLITS["gate"]) and not set(FRESH) & set(eth3d.SPLITS["heldout"])


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=CODE.parent, text=True).strip()


def tree_state() -> dict:
    return {"code": str(CODE), "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}


def scenes_of(split: str, limit: int | None) -> tuple[str, ...]:
    if split not in SPLITS:
        sys.exit(f"split {split!r}: only {sorted(SPLITS)} (the frozen held-out split is never loaded)")
    if limit and split == "fresh":
        sys.exit("--limit is a dry run and is refused on the fresh split")
    return SPLITS[split][:limit] if limit else SPLITS[split]


def check_disk(path: Path):
    free = shutil.disk_usage(path).free / 1e9
    if free < MIN_FREE_GB:
        sys.exit(f"BLOCKED: {free:.0f} GB free under {path}, below {MIN_FREE_GB} GB")
    return free


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def _save(path: Path, t: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"out": t.contiguous()}, str(path))


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def _windows_gt(sc, win, d):
    sl = (slice(win.y0, win.y0 + win.h), slice(win.x0, win.x0 + win.w))
    return metrics.ground_truth_rows(d, sc.gt[sl], sc.nocc[sl])


# ------------------------------------------------------------------------------------------------ references
def cmd_refs(a):
    """ref_fp32 and ref_bf16 of every stage tap of one split, as code/scripts/make_refs.py makes them."""
    import tao_ref
    from tt_ffs._vendor.tt_med_common import refmanifest

    scenes = scenes_of(a.split, a.limit)
    state = tree_state()
    if a.split == "fresh" and state["dirty"]:
        sys.exit("commit first: the manifest records port_commit")
    torch.set_num_threads(refmanifest.CANONICAL_THREADS)
    host = refmanifest.host_env()
    if host["deviations"] and a.split == "fresh":
        sys.exit(f"off the canonical environment: {host['deviations']}")
    check_disk(a.out)
    cfg, ckpt = DEFAULT, Path(os.environ["FFS_CKPT"])
    entries, gt_rows, windows = [], {}, []
    for role, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        model, report = tao_ref.build(ckpt, tao_ref.bp2_config(cfg.max_disp, cfg.iters, cfg.gwc_normalize))
        if report["missing"] or report["unexpected"]:
            sys.exit(f"checkpoint does not load cleanly: {report}")
        if role == "bf16":
            tao_ref.to_bf16(model)
        stacks: dict[str, list[torch.Tensor]] = {s: [] for s in tao_ref.STAGES}
        windows, t0 = [], time.time()
        for name in scenes:
            sc = eth3d.load(name)
            left, right, win = prepare(sc.left, sc.right, cfg.height, cfg.width)
            out = tao_ref.run(model, left, right, cfg.iters, cfg.disp4, dtype)
            for s in tao_ref.STAGES:
                stacks[s].append(out[s])
            windows.append([win.y0, win.x0, win.h, win.w])
            gt_rows.setdefault(role, {})[name] = _windows_gt(sc, win, out["disp"][0, 0, :win.h, :win.w].numpy())
            print(f"{role} {a.split} {name} {time.time() - t0:.1f}s", flush=True)
        for s in tao_ref.STAGES:
            t = torch.cat(stacks[s])
            p = a.out / "refs" / f"{a.split}.{role}.{s}.safetensors"
            _save(p, t)
            entries.append(refmanifest.entry(a.out, p, role=role, sample=s, split=a.split, tensor=t))
        del model, stacks
    doc = refmanifest.build(PORT, state["commit"], entries, host)
    doc["reference"] = {"code": f"NVIDIA-TAO/tao-pytorch@{tao_ref.TAO_COMMIT}", "loader": "ckpt_utils.load_ffs_pretrained",
                        "checkpoint_sha256": refmanifest.file_sha256(ckpt), "settings": {
                            "max_disp": cfg.max_disp, "iters": cfg.iters, "gwc_normalize": cfg.gwc_normalize,
                            "height": cfg.height, "width": cfg.width},
                        "paths_relative_to": "the run's OUT directory", "dirty_tree": state["dirty"]}
    _write(a.out / "refs" / f"manifest.{a.split}.json", doc)
    _write(a.out / "refs" / f"meta.{a.split}.json", {"scenes": list(scenes), "windows": windows})
    _write(a.out / "refs" / f"ground_truth.{a.split}.json", gt_rows)
    print(f"wrote {len(entries)} entries, deviations {host['deviations']}")


# ------------------------------------------------------------------------------------------------ device
def run_scenes(model, ops, scenes, swap: bool = False):
    """cleanroom_v2.run_split over an explicit scene list: every stage tap in the reference layout, the
    ground-truth rows and the eager wall time of each forward."""
    from tt_ffs.model import Taps

    stacks = {s: [] for s in STAGES}
    gt_rows, secs = {}, []
    for name in scenes:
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
        gt_rows[name] = _windows_gt(sc, win, stacks["disp"][-1][0, 0, :win.h, :win.w].numpy())
        print(f"{name} {secs[-1]:.3f}s", flush=True)
    return {s: torch.cat(v) for s, v in stacks.items()}, gt_rows, secs


def trace_check(model, ops, scenes, eager: torch.Tensor) -> dict:
    """Traced disparity of every scene against the eager one [N, 1, H, W] (GATES_PREREG section 4)."""
    from tt_ffs.tt.traced import TracedFFS

    pairs = []
    for name in scenes:
        sc = eth3d.load(name)
        left, right, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
        pairs.append((name, left.permute(0, 2, 3, 1).contiguous(), right.permute(0, 2, 3, 1).contiguous()))
    tr = TracedFFS(model, ops)
    tr.capture(pairs[0][1], pairs[0][2])
    eq, diff = {}, {}
    for i, (name, left, right) in enumerate(pairs):
        traced = tr(left, right)[0]
        eq[name] = bool(torch.equal(traced, eager[i, 0]))
        diff[name] = float((traced - eager[i, 0]).abs().max())
    tr.close()
    print("trace == eager", all(eq.values()), "max abs diff", max(diff.values()), flush=True)
    return {"trace_equals_eager": eq, "trace_eager_max_abs": diff, "all_equal": all(eq.values())}


def cmd_device(a):
    from tt_ffs import weights
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps

    scenes = scenes_of(a.split, a.limit)
    state = tree_state()
    if state["dirty"] and not a.limit:
        sys.exit("the tree has uncommitted changes")
    if a.split == "fresh" and not (a.out / "refs" / "bounds.fresh.json").is_file():
        sys.exit("fresh-scene device runs start only after the fresh references and bounds exist (prereg section 4)")
    check_disk(a.out)
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    with open_device(trace_region_size=(1 << 28) if a.trace else 0) as dev:
        for profile in a.profile:
            t0 = time.time()
            ops = TTOps(dev, profile)
            model = FFSNetwork(sd, ops, DEFAULT)
            outs, gt, secs = run_scenes(model, ops, scenes)
            run = f"{a.tag}.{profile}.{a.split}"
            rec = {"tag": a.tag, "profile": profile, "split": a.split, "scenes": list(scenes), "tree": state,
                   "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "hash": {s: sha(v) for s, v in outs.items()}, "ground_truth": gt, "eager_s": secs,
                   "host_ops": sorted(ops.host_calls), "saved": not a.hash_only}
            if not a.hash_only:
                for s, v in outs.items():
                    _save(a.out / "device" / f"{run}.{s}.safetensors", v)
            _write(a.out / "device" / f"{run}.json", rec)               # kept if the trace check fails
            print(run, "done", f"{time.time() - t0:.0f}s", flush=True)
            if a.trace:
                rec["trace"] = trace_check(model, ops, scenes, outs["disp"])
                _write(a.out / "device" / f"{run}.json", rec)
            del model, ops, outs
        if a.controls:
            gate = scenes_of("gate", a.limit)
            rec = {"tag": a.tag, "profile": "accurate", "split": "gate", "tree": state, "controls": {}}
            for name, flags in CONTROLS.items():
                ops = TTOps(dev, "accurate")
                model = FFSNetwork(sd, ops, DEFAULT, controls=flags)
                outs, gt, _ = run_scenes(model, ops, gate, swap=name.startswith("N1"))
                _save(a.out / "device" / f"{a.tag}.control.{name}.gate.disp.safetensors", outs["disp"])
                rec["controls"][name] = {"ground_truth": gt, "hash": sha(outs["disp"]), "scenes": list(gate)}
                del model, ops, outs
            _write(a.out / "device" / f"{a.tag}.controls.json", rec)


def cmd_speed(a):
    """Traced device ms and end-to-end ms of `accurate` on gate scene 0 (GATES_PREREG section 4: the median of 20
    traced runs after 3 warm-up runs)."""
    import ttnn
    from tt_ffs import weights
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.device import open_device
    from tt_ffs.tt.ops import TTOps
    from tt_ffs.tt.traced import TracedFFS

    state = tree_state()
    sd = weights.load_state_dict(Path(os.environ["FFS_CKPT"]))
    sc = eth3d.load(SPLITS["gate"][0])
    left, right, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
    left, right = left.permute(0, 2, 3, 1).contiguous(), right.permute(0, 2, 3, 1).contiguous()
    with open_device(trace_region_size=1 << 28) as dev:
        ops = TTOps(dev, "accurate")
        tr = TracedFFS(FFSNetwork(sd, ops, DEFAULT), ops)
        tr.capture(left, right)
        tr.write_inputs(left, right)
        dev_ms, e2e_ms = [], []
        for i in range(23):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            tr.replay(blocking=True)
            ttnn.synchronize_device(dev)
            if i >= 3:
                dev_ms.append((time.perf_counter() - t0) * 1e3)
        for i in range(23):
            t0 = time.perf_counter()
            lt, rt, _ = prepare(sc.left, sc.right, DEFAULT.height, DEFAULT.width)
            tr(lt.permute(0, 2, 3, 1).contiguous(), rt.permute(0, 2, 3, 1).contiguous())
            if i >= 3:
                e2e_ms.append((time.perf_counter() - t0) * 1e3)
        tr.close()
    rec = {"tag": a.tag, "tree": state, "scene": SPLITS["gate"][0], "profile": "accurate",
           "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "device_ms_median": statistics.median(dev_ms), "device_ms": dev_ms,
           "e2e_ms_median": statistics.median(e2e_ms), "e2e_ms": e2e_ms}
    n = 1 + len(list(a.out.glob(f"speed.{a.tag}.*.json")))
    _write(a.out / f"speed.{a.tag}.{n}.json", rec)
    print(a.tag, "device", rec["device_ms_median"], "e2e", rec["e2e_ms_median"], flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def _metric_rows(stage, x, ref, valid):
    if stage == "disp":
        return metrics.disparity_rows(x, ref, valid)
    return {metrics.STAGE_ROWS[stage]: metrics.pcc(x, ref)}


class Refs:
    """The fp32 and bf16 references of one split, their manifest refs and e_ref metrics (computed once)."""

    def __init__(self, split, doc, root, cache, meta):
        from tt_ffs._vendor.tt_med_common import refmanifest

        assert tuple(meta["scenes"]) == SPLITS[split], (split, meta["scenes"])
        self.split, self.root, self.cache, self.scenes = split, Path(root), Path(cache), list(meta["scenes"])
        self.doc = {**doc, "entries": [e for e in doc["entries"] if e["split"] == split]}   # this split's files only
        windows = meta["windows"]
        self.valid = metrics.valid_mask([(w[2], w[3]) for w in windows],
                                        (len(windows), 1, DEFAULT.height, DEFAULT.width))
        self.problems = refmanifest.verify(self.doc, self.root)
        if len(self.doc["entries"]) != 2 * len(STAGES):
            self.problems.append(f"{split}: {len(self.doc['entries'])} manifest entries, not {2 * len(STAGES)}")
        self._rm, self._e = refmanifest, {}

    def tensor(self, role, stage):
        return load_file(str(self.cache / f"{self.split}.{role}.{stage}.safetensors"))["out"]

    def e(self, stage):
        if stage not in self._e:
            self._e[stage] = _metric_rows(stage, self.tensor("bf16", stage), self.tensor("fp32", stage), self.valid)
        return self._e[stage]

    def ref(self, role, stage):
        return self._rm.ref_for(self.doc, self.root, role=role, sample=stage, split=self.split)


def score_run(refs: Refs, label: str, load, stages=STAGES) -> list[dict]:
    from tt_ffs._vendor.tt_med_common import gates_v2

    rows = []
    for stage in stages:
        x = load(stage)
        e = refs.e(stage)
        d = _metric_rows(stage, x, refs.tensor("fp32", stage), refs.valid) if x is not None else {k: None for k in e}
        for metric in e:
            r = gates_v2.evaluate(gates_v2.Row(f"{label}/{metric}", metric, d[metric], e[metric],
                                               refs.ref("fp32", stage), refs.ref("bf16", stage)))
            rows.append({"key": r.key, "metric": metric, "device": d[metric], "ref_bf16": e[metric],
                         "verdict": r.verdict, "type": r.type, "d_device": r.d_device, "e_ref": r.e_ref,
                         "bound": r.bound, "d_over_bound": (r.d_device / r.bound) if r.d_device is not None and r.bound
                         else None, "reason": r.reason})
        del x
    return rows


def per_scene(refs: Refs, disp: torch.Tensor) -> dict:
    """Descriptive only: each scene's distance to ref_fp32 and pixels more than 1 and 3 px off."""
    fp32 = refs.tensor("fp32", "disp")
    out = {}
    for i, name in enumerate(refs.scenes):
        m = refs.valid[i]
        e = (disp[i][m] - fp32[i][m]).abs()
        out[name] = {"d_pcc": 1 - metrics.pcc(disp[i][m], fp32[i][m]), "n_gt1": int((e > 1).sum()),
                     "n_gt3": int((e > 3).sum()), "max": float(e.max())}
    return out


def _fresh_refs(out: Path) -> Refs:
    return Refs("fresh", json.loads((out / "refs" / "manifest.fresh.json").read_text()), out, out / "refs",
                json.loads((out / "refs" / "meta.fresh.json").read_text()))


def bounds_of(refs: Refs) -> dict:
    """Every row's e_ref and bound from the references alone (as freeze_gates.py), keyed `split.metric`."""
    from tt_ffs._vendor.tt_med_common import gates_v2

    out = {}
    for stage in STAGES:
        for metric, v in refs.e(stage).items():
            kind = gates_v2.metric_type(metric)
            e = gates_v2._DISTANCE[kind](v)
            out[f"{refs.split}.{metric}"] = {"metric": metric, "type": kind, "ref_bf16": v, "e_ref": e,
                                             "bound": gates_v2.K * e + gates_v2.FLOORS[kind]}
    return out


def cmd_bounds(a):
    refs = _fresh_refs(a.out)
    if refs.problems:
        sys.exit(f"reference problems: {refs.problems}")
    path = a.out / "refs" / "bounds.fresh.json"
    if path.exists():
        sys.exit(f"{path} exists; bounds are written once")
    _write(path, {"computed_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                  "manifest_sha256": hashlib.sha256((a.out / "refs" / "manifest.fresh.json").read_bytes()).hexdigest(),
                  "rows": bounds_of(refs)})
    print(json.dumps({k: v["bound"] for k, v in bounds_of(refs).items()}, indent=1))


def _same_device_code(commit: str) -> bool:
    """Whether `commit`'s code/tt_ffs, tests aside, equals the pre-registered one (checked in the scorer's repo)."""
    r = subprocess.run(["git", "diff", "--quiet", PREREG_COMMIT, commit, "--", "code/tt_ffs",
                        ":(exclude)code/tt_ffs/tests"], cwd=CODE.parent)
    return r.returncode == 0


def identity_problems(rec: dict, split: str, scenes, after: str | None) -> list[str]:
    """What makes a device record unusable for the verdict: a dirty or unexpected tree, a partial scene list, or a
    fresh-scene run older than the fresh bounds."""
    tree, tag, out = rec.get("tree") or {}, rec.get("tag"), []
    if tree.get("dirty") is not False:
        out.append("tree dirty or not recorded")
    if tag == "base" and tree.get("commit") != BASE_COMMIT:
        out.append(f"base commit {tree.get('commit')} is not {BASE_COMMIT}")
    if tag == "new" and not (tree.get("commit") and _same_device_code(tree["commit"])):
        out.append(f"new commit {tree.get('commit')}: device code differs from {PREREG_COMMIT}")
    if tag not in ("base", "new"):
        out.append(f"tag {tag!r}")
    if list(scenes or []) != list(SPLITS[split]):
        out.append(f"scenes {scenes} are not the full {split} split")
    if split == "fresh" and (after is None or rec.get("date") is None
                             or dt.datetime.fromisoformat(rec["date"]) <= dt.datetime.fromisoformat(after)):
        out.append(f"fresh run at {rec.get('date')} is not after the fresh bounds ({after})")
    return out


def cmd_score(a):
    from tt_ffs._vendor.tt_med_common import gates_v2

    dev_dir = a.out / "device"
    gate_doc = json.loads((a.gate_root / "eval" / "v2" / "reference_manifest.v2.json").read_text())
    gate_meta = json.loads((a.gate_root / "eval" / "v2" / "refs_meta.json").read_text())["gate"]
    refs = {"fresh": _fresh_refs(a.out),
            "gate": Refs("gate", gate_doc, a.gate_root, a.gate_root / "eval" / "cache" / "v2", gate_meta)}
    frozen = {"fresh": a.out / "refs" / "bounds.fresh.json", "gate": a.gate_root / "eval" / "v2" / "bounds.json"}
    for split, r in refs.items():                       # the bounds scored here must be the ones written before
        rows = json.loads(frozen[split].read_text())["rows"] if frozen[split].is_file() else {}
        rows = {k: v for k, v in rows.items() if k.startswith(f"{split}.")}
        now = bounds_of(r)
        if set(rows) != set(now) or any(abs(rows[k]["bound"] - now[k]["bound"]) > 1e-15 for k in now):
            r.problems.append(f"{split}: bounds differ from {frozen[split].name} or it is missing")
    bounds_at = (json.loads(frozen["fresh"].read_text()).get("computed_at") if frozen["fresh"].is_file() else None)
    out = {"schema": f"{PORT}/prereg-precision-1", "prereg": "docs/PREREG_PRECISION_2026-12-25.md",
           "scored_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "scorer": tree_state(),
           "manifest_problems": {s: r.problems for s, r in refs.items()}, "run_problems": {}, "runs": {},
           "controls": {}}
    for meta_path in sorted(dev_dir.glob("*.json")):
        rec = json.loads(meta_path.read_text())
        if "controls" in rec:
            continue
        run = meta_path.stem
        if run != f"{rec.get('tag')}.{rec.get('profile')}.{rec.get('split')}":
            out["run_problems"][run] = [f"file name does not match the record {rec.get('tag')}.{rec.get('profile')}."
                                        f"{rec.get('split')}"]
            continue
        problems = identity_problems(rec, rec["split"], rec.get("scenes"), bounds_at)
        if problems:
            out["run_problems"][run] = problems
        entry = {k: rec[k] for k in ("tag", "profile", "split", "tree", "hash", "ground_truth", "eager_s",
                                     "host_ops", "saved")}
        entry["trace"] = rec.get("trace")
        if rec["saved"]:
            r = refs[rec["split"]]
            entry["rows"] = score_run(r, f"{rec['tag']}.{rec['profile']}/{rec['split']}",
                                      lambda s, run=run: load_file(str(dev_dir / f"{run}.{s}.safetensors"))["out"])
            entry["per_scene"] = per_scene(r, load_file(str(dev_dir / f"{run}.disp.safetensors"))["out"])
            entry["verdict"] = _port(entry["rows"])
        out["runs"][run] = entry
        print(run, entry.get("verdict"), flush=True)
    ref_rows = {}
    for split, r in refs.items():
        ref_rows[split] = {"per_scene_bf16": per_scene(r, r.tensor("bf16", "disp"))}
    out["references"] = ref_rows
    ctl = dev_dir / "new.controls.json"
    if ctl.is_file():
        crec = json.loads(ctl.read_text())
        problems = identity_problems({**crec, "tag": "new"}, "gate", SPLITS["gate"], None)
        problems += [f"control {k}: scenes {v.get('scenes')}" for k, v in crec["controls"].items()
                     if v.get("scenes") != list(SPLITS["gate"])]
        if set(crec["controls"]) != set(CONTROLS):
            problems.append(f"controls {sorted(crec['controls'])} are not {sorted(CONTROLS)}")
        if problems:
            out["run_problems"]["new.controls"] = problems
        for name in crec["controls"]:
            path = dev_dir / f"new.control.{name}.gate.disp.safetensors"
            rows = score_run(refs["gate"], f"control:{name}/gate", lambda s, p=path: load_file(str(p))["out"],
                             stages=("disp",))
            v = _port(rows)
            out["controls"][name] = {"s5_verdict": v, "rows": rows, "fails_as_required": v == gates_v2.FAIL}
    out["criteria"], out["verdict"] = criteria(out)
    _write(a.out / "results.json", out)
    for name, c in out["criteria"].items():
        print(f"{name}: {c}")
    print("VERDICT", out["verdict"])


def _port(rows) -> str:
    """gates_v2.port_verdict of scored rows."""
    from types import SimpleNamespace

    from tt_ffs._vendor.tt_med_common import gates_v2

    return gates_v2.port_verdict([SimpleNamespace(verdict=x["verdict"]) for x in rows])


def criteria(out: dict) -> tuple[dict, str]:
    """The prereg's section 5, mechanically (with addendum 1): INCONCLUSIVE if a reference, a bound or a run fails
    verification; else FAIL if a gated row of the new `accurate` fails or a row goes from PASS to FAIL; else
    INCONCLUSIVE if anything needed is missing, not PASS or FAIL, or a control is broken; else PASS."""
    runs, fails, incon, c = out["runs"], [], [], {}

    def rows(run):
        return {x["metric"]: x["verdict"] for x in runs.get(run, {}).get("rows", [])}

    for n, split in ((1, "fresh"), (2, "gate")):
        v = rows(f"new.accurate.{split}")
        bad = sorted(k for k, x in v.items() if x != "PASS")
        c[f"C{n}_new_accurate_{split}_all_14_pass"] = {"rows": len(v), "pass": len(v) - len(bad), "not_pass": bad}
        fails += [f"new.accurate/{split}/{k}" for k in bad if v[k] == "FAIL"]
        incon += [f"new.accurate/{split}/{k} {v[k]}" for k in bad if v[k] != "FAIL"]
        if len(v) != 14:
            incon.append(f"new.accurate.{split}: {len(v)} rows")
    regress = []
    for profile in ("accurate", "fast"):
        b, n = rows(f"base.{profile}.fresh"), rows(f"new.{profile}.fresh")
        if len(b) != 14 or len(n) != 14:
            incon.append(f"{profile}.fresh: base {len(b)} / new {len(n)} rows")
        for k, x in b.items():
            if x == "PASS" and n.get(k) == "FAIL":
                regress.append(f"{profile}/fresh/{k}")
            elif x == "PASS" and n.get(k) != "PASS":
                incon.append(f"{profile}/fresh/{k}: base PASS, new {n.get(k)}")
    same = {}
    for split in ("fresh", "gate"):
        b, n = runs.get(f"base.fast.{split}"), runs.get(f"new.fast.{split}")
        same[split] = (b["hash"] == n["hash"]) if b and n else None
    if same["gate"] is not True:
        incon.append(f"fast gate taps bit-identical to base: {same['gate']}")
    fails += regress
    c["C3_no_pass_to_fail"] = {"pass_to_fail": regress, "fast_bit_identical": same}
    ctl = out["controls"]
    c["C4_controls_fail"] = {k: v["s5_verdict"] for k, v in ctl.items()}
    if set(ctl) != set(CONTROLS) or not all(v["fails_as_required"] for v in ctl.values()):
        incon.append(f"controls: {c['C4_controls_fail']} (N1, N2 and N3 must each FAIL)")
    problems = [p for v in out["manifest_problems"].values() for p in v]
    problems += [f"run {k}: {p}" for k, v in out.get("run_problems", {}).items() for p in v]
    c["C5_references_and_runs_ok"] = {"problems": problems}
    c["fail_reasons"], c["inconclusive_reasons"] = fails, incon
    if problems:                    # rows scored on unverified references, bounds or runs decide nothing
        return c, "INCONCLUSIVE"
    return c, "FAIL" if fails else "INCONCLUSIVE" if incon else "PASS"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs")
    r.add_argument("out", type=Path)
    r.add_argument("--split", default="fresh")
    r.add_argument("--limit", type=int)
    d = sub.add_parser("device")
    d.add_argument("out", type=Path)
    d.add_argument("tag", choices=("base", "new"))
    d.add_argument("--profile", action="append", choices=("accurate", "fast"), default=[])
    d.add_argument("--split", default="fresh")
    d.add_argument("--limit", type=int)
    d.add_argument("--trace", action="store_true")
    d.add_argument("--controls", action="store_true")
    d.add_argument("--hash-only", action="store_true")
    s = sub.add_parser("speed")
    s.add_argument("out", type=Path)
    s.add_argument("tag", choices=("base", "new"))
    b = sub.add_parser("bounds")
    b.add_argument("out", type=Path)
    c = sub.add_parser("score")
    c.add_argument("out", type=Path)
    c.add_argument("--gate-root", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"refs": cmd_refs, "device": cmd_device, "speed": cmd_speed, "bounds": cmd_bounds, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
