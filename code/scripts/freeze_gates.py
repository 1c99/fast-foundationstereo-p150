"""Write the gates files in the packaging layout from the v2 references alone (docs/GATES_PREREG.md).

    python code/scripts/freeze_gates.py            # from the references alone: eval/v2/bounds.json (refuses to overwrite)
    python code/scripts/freeze_gates.py --values   # after the v2 run: the tests' gates files with the device values

The threshold of every row is its v2 bound in the metric's own units (PCC >= 1 - bound, NRMSE <= bound, agreement
>= 1 - bound), the same for both profiles: the bound depends only on ref_bf16 against ref_fp32.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "code")]

import cleanroom_v2 as cr  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from tt_ffs import metrics  # noqa: E402
from tt_ffs._vendor.tt_med_common import gates_v2  # noqa: E402
from tt_ffs.config import DEFAULT  # noqa: E402

TESTS = ROOT / "code" / "tt_ffs" / "tests"
BOUNDS = ROOT / "eval" / "v2" / "bounds.json"


def bounds() -> dict:
    meta = json.loads(cr.META.read_text())
    out = {}
    for split in ("gate", "heldout"):
        valid = metrics.valid_mask([(w[2], w[3]) for w in meta[split]["windows"]],
                                   (len(meta[split]["windows"]), 1, DEFAULT.height, DEFAULT.width))
        for stage in cr.STAGES:
            fp32 = load_file(str(cr.CACHE / f"{split}.fp32.{stage}.safetensors"))["out"]
            bf16 = load_file(str(cr.CACHE / f"{split}.bf16.{stage}.safetensors"))["out"]
            for metric, v in cr._metric_rows(stage, bf16, fp32, valid).items():
                kind = gates_v2.metric_type(metric)
                e = gates_v2._DISTANCE[kind](v)
                bound = gates_v2.K * e + gates_v2.FLOORS[kind]
                lower = kind != "relative_error"
                out[f"{split}.{metric}"] = {"threshold": 1 - bound if lower else bound,
                                            "direction": "min" if lower else "max", "metric": metric,
                                            "type": kind, "ref_bf16": v, "e_ref": e, "bound": bound}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", action="store_true")
    a = ap.parse_args()
    if not a.values:
        if BOUNDS.exists():
            sys.exit(f"{BOUNDS.relative_to(ROOT)} is frozen; a new freeze needs a new prereg version")
        doc = {"frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "rows": bounds()}
        BOUNDS.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"{len(doc['rows'])} rows -> {BOUNDS.relative_to(ROOT)}")
        return
    frozen = json.loads(BOUNDS.read_text())
    now, b = frozen["frozen_at"], frozen["rows"]
    results = json.loads((cr.EVIDENCE / "results.json").read_text())
    dev = {}
    if results:
        for row in results["rows"]:
            if row["key"].startswith("control"):
                continue
            profile, split, metric = row["key"].split("/")
            dev.setdefault(f"{split}.{metric}", {})[profile] = row["device"]
    default = results["default_profile"]
    note = ("Thresholds are the pre-registered v2 bounds (docs/GATES_PREREG.md), K = 1.5 times the distance of the "
            "test PC's CPU ref_bf16 from ref_fp32 plus the type floor, in the metric's own units; the same for both "
            "profiles (eval/v2/bounds.json, computed from the references alone). The bounds were committed after two "
            "development passes of the v2 runner on the device, which the committed run reproduces bit for bit "
            "(docs/GATES_DEVIATIONS.md). value_at_freeze "
            f"is the device value of the default profile ({default}) in the committed v2 run (results.json); "
            "by_profile holds every profile. A row the default profile failed is not under gates: it is under "
            "known_failures with its pre-registered threshold and the measured values, and its v2 verdict stays FAIL. "
            "known_failures also lists the failing rows of the other profiles. Nothing is loosened.")
    e2e, pcc, known = {}, {}, {}
    for key, g in b.items():
        row = {k: g[k] for k in ("threshold", "direction", "metric")}
        row.update(type=g["type"], ref_bf16=g["ref_bf16"], frozen_at=now)
        vals = dev[key]
        row.update(value_at_freeze=vals[default], by_profile=vals)
        failed = []
        for prof, v in vals.items():
            ok = v >= g["threshold"] if g["direction"] == "min" else v <= g["threshold"]
            if not ok:
                known.setdefault(prof, {})[key] = {"value": v, "threshold": g["threshold"],
                                                   "direction": g["direction"]}
                failed.append(prof)
        if default not in failed:
            (e2e if key.split(".", 1)[1] in metrics.S5_ROWS else pcc)[key] = row
    for name, rows in (("test_e2e_device.gates.json", e2e), ("test_pcc_device.gates.json", pcc)):
        is_s5 = name.startswith("test_e2e")
        kf = {p: {k: v for k, v in f.items() if (k.split(".", 1)[1] in metrics.S5_ROWS) == is_s5}
              for p, f in known.items()}
        doc = {"version": 1, "note": note, "default_profile": default, "gates": rows,
               "known_failures": {p: f for p, f in kf.items() if f}}
        (TESTS / name).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(e2e)} e2e rows, {len(pcc)} stage rows")


if __name__ == "__main__":
    main()
