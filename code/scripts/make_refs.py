"""ref_fp32 and ref_bf16 of every stage tap, for both splits, and their v2 manifest (docs/GATES_PREREG.md).

    FFS_TAO_ROOT=... FFS_ETH3D=... FFS_CKPT=<model_best_bp2_serialize.pth> \\
    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \\
    python code/scripts/make_refs.py

Tensors go to eval/cache/v2/ (not committed). The manifest (eval/v2/reference_manifest.v2.json), the scene windows
(eval/v2/refs_meta.json) and the references' ground-truth errors (packaging/evidence/pc_cpu/refs_ground_truth.json)
are committed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "code")]

import eth3d  # noqa: E402
import tao_ref  # noqa: E402
from tt_ffs import metrics  # noqa: E402
from tt_ffs._vendor.tt_med_common import refmanifest  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402
from tt_ffs.host.preprocess import prepare  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "v2"
MANIFEST = ROOT / "eval" / "v2" / "reference_manifest.v2.json"
META = ROOT / "eval" / "v2" / "refs_meta.json"
GT_EVIDENCE = ROOT / "packaging" / "evidence" / "pc_cpu" / "refs_ground_truth.json"
ROLES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def ref_path(split: str, role: str, stage: str) -> Path:
    return CACHE / f"{split}.{role}.{stage}.safetensors"


def main() -> None:
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True):
        sys.exit("commit first: the manifest records port_commit")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    torch.set_num_threads(refmanifest.CANONICAL_THREADS)
    host = refmanifest.host_env()
    if host["deviations"]:
        sys.exit(f"off the canonical environment: {host['deviations']}")
    cfg = DEFAULT
    ckpt = Path(os.environ["FFS_CKPT"])
    entries, meta, gt_rows = [], {}, {}
    for role, dtype in ROLES.items():
        model, report = tao_ref.build(ckpt, tao_ref.bp2_config(cfg.max_disp, cfg.iters, cfg.gwc_normalize))
        if report["missing"] or report["unexpected"]:
            sys.exit(f"checkpoint does not load cleanly: {report}")
        if role == "bf16":
            tao_ref.to_bf16(model)
        for split, scenes in eth3d.SPLITS.items():
            stacks: dict[str, list[torch.Tensor]] = {s: [] for s in tao_ref.STAGES}
            windows, t0 = [], time.time()
            for name in scenes:
                sc = eth3d.load(name)
                left, right, win = prepare(sc.left, sc.right, cfg.height, cfg.width)
                out = tao_ref.run(model, left, right, cfg.iters, cfg.disp4, dtype)
                for s in tao_ref.STAGES:
                    stacks[s].append(out[s])
                windows.append([win.y0, win.x0, win.h, win.w])
                d = out["disp"][0, 0, :win.h, :win.w].numpy()
                gt = sc.gt[win.y0:win.y0 + win.h, win.x0:win.x0 + win.w]
                m = sc.nocc[win.y0:win.y0 + win.h, win.x0:win.x0 + win.w]
                gt_rows.setdefault(role, {}).setdefault(split, {})[name] = metrics.ground_truth_rows(d, gt, m)
                print(f"{role} {split} {name} {time.time() - t0:.1f}s", flush=True)
            meta[split] = {"scenes": list(scenes), "windows": windows}
            for s in tao_ref.STAGES:
                t = torch.cat(stacks[s])
                p = ref_path(split, role, s)
                p.parent.mkdir(parents=True, exist_ok=True)
                save_file({"out": t.contiguous()}, str(p))
                entries.append(refmanifest.entry(ROOT, p, role=role, sample=s, split=split, tensor=t))
        del model
    doc = refmanifest.build("fast-foundationstereo-p150", commit, entries, host)
    doc["reference"] = {"code": f"NVIDIA-TAO/tao-pytorch@{tao_ref.TAO_COMMIT}", "loader": "ckpt_utils.load_ffs_pretrained",
                        "checkpoint_sha256": refmanifest.file_sha256(ckpt), "settings": {
                            "max_disp": cfg.max_disp, "iters": cfg.iters, "gwc_normalize": cfg.gwc_normalize,
                            "height": cfg.height, "width": cfg.width}}
    for path, obj in ((MANIFEST, doc), (META, meta), (GT_EVIDENCE, gt_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=1) + "\n")
    print(f"wrote {len(entries)} entries")


if __name__ == "__main__":
    main()
