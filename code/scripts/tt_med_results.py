#!/usr/bin/env python3
"""Write cleanroom-v2/results.tt-med.json: the v2 result of results.json in the tt-med result schema.

    python code/scripts/tt_med_results.py           # write it
    python code/scripts/tt_med_results.py --check   # exit 1 unless the committed file is what this writes

The tt-med release tools and the tt-med registry read results in the tt-med schema (`tt-med/gates-v2-result/v1`).
This script re-formats the committed results.json into it; it re-scores nothing. Every profile row is copied with
its device value, distances, bound, verdict and reason, and the counts and the port verdict are the pre-registered
roll-up of those rows, which must equal results.json's `port_verdict`. The negative-control rows are not gate rows
(docs/GATES_PREREG.md section 4); their per-control verdicts are copied under `controls`. The run's commit and the
scoring date come from the committed run records and from git; the host is the reference manifest's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_ffs._vendor.tt_med_common import gates_v2  # noqa: E402

V2 = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"
SOURCE = V2 / "results.json"
OUT = V2 / "results.tt-med.json"
MANIFEST = "eval/v2/reference_manifest.v2.json"
PORT = "fast-foundationstereo-p150"
PROFILES = ("accurate", "fast")
VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE", "NO-DATA", "NOT-GATED")
# The commit that first added results.json, so the scoring date is the one git recorded for the run.
SCORED_COMMIT = "0823acc"


def scored() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", "-s", "--format=%aI", SCORED_COMMIT], check=True,
                          capture_output=True, text=True).stdout.strip()


def roll_up(counts: Counter) -> str:
    for v in ("FAIL", "INCONCLUSIVE", "PASS"):
        if counts[v]:
            return v
    return "NO-DATA"


def build(when: str) -> dict:
    src = json.loads(SOURCE.read_text())
    if src["schema"] != f"{PORT}/cleanroom-v2":
        raise SystemExit(f"{SOURCE.name}: unexpected schema {src['schema']!r}")
    runs = [json.loads((V2 / f"device_run.{p}.json").read_text()) for p in PROFILES]
    commits = {r["commit"] for r in runs}
    if len(commits) != 1:
        raise SystemExit(f"the device runs name different commits: {sorted(commits)}")
    manifest = json.loads((ROOT / MANIFEST).read_text())
    rows = []
    for r in src["rows"]:
        profile, split, metric = r["key"].split("/")
        if profile.startswith("control:"):
            continue
        if profile not in PROFILES or metric != r["metric"]:
            raise SystemExit(f"unexpected row {r['key']}")
        rows.append({"key": f"{profile}:{split}.{metric}", "profile": profile, "split": split, "metric": metric,
                     **{k: r[k] for k in ("type", "device", "ref_bf16", "d_device", "e_ref", "bound", "verdict",
                                          "reason")}})
    counts = Counter(r["verdict"] for r in rows)
    verdict = roll_up(counts)
    if verdict != src["port_verdict"]:
        raise SystemExit(f"roll-up {verdict} differs from results.json port_verdict {src['port_verdict']}")
    return {
        "schema": "tt-med/gates-v2-result/v1",
        "port": PORT,
        "port_commit": commits.pop(),
        "prereg": f"{src['prereg']} (tt-med-common gates v2, vendored under code/tt_ffs/_vendor/tt_med_common)",
        "K": gates_v2.K,
        "floors": dict(gates_v2.FLOORS),
        "overrides": {},
        "manifest": {"path": MANIFEST, "sha256": hashlib.sha256((ROOT / MANIFEST).read_bytes()).hexdigest(),
                     "problems": src["manifest_problems"]},
        "scored": when,
        "host": manifest["host"],
        "verdict": verdict,
        "counts": {v: counts[v] for v in VERDICTS},
        "rows": rows,
        "controls": src["controls"],
        "source": {"file": SOURCE.name, "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   "note": "re-formatted from results.json by code/scripts/tt_med_results.py; nothing re-scored"},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(build(scored()), indent=1) + "\n"
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is not what this script writes", file=sys.stderr)
            return 1
        print("ok")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
