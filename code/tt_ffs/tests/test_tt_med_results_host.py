import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"


def _load():
    return json.loads((V2 / "results.json").read_text()), json.loads((V2 / "results.tt-med.json").read_text())


def test_tt_med_rows_are_the_scored_rows_unchanged():
    src, out = _load()
    gated = {r["key"]: r for r in src["rows"] if not r["key"].startswith("control:")}
    assert len(out["rows"]) == len(gated) == 56
    for r in out["rows"]:
        s = gated[f"{r['profile']}/{r['split']}/{r['metric']}"]
        for k in ("type", "device", "ref_bf16", "d_device", "e_ref", "bound", "verdict", "reason"):
            assert r[k] == s[k], (r["key"], k)


def test_tt_med_verdict_is_the_roll_up_and_equals_results_json():
    src, out = _load()
    counts = Counter(r["verdict"] for r in out["rows"])
    assert {k: v for k, v in out["counts"].items() if v} == dict(counts)
    assert out["verdict"] == src["port_verdict"] == ("FAIL" if counts["FAIL"] else out["verdict"])
    assert out["controls"] == src["controls"]
    assert out["source"]["sha256"] == hashlib.sha256((V2 / "results.json").read_bytes()).hexdigest()


def test_tt_med_manifest_sha_is_the_shipped_manifest():
    _, out = _load()
    assert out["manifest"]["sha256"] == hashlib.sha256((ROOT / out["manifest"]["path"]).read_bytes()).hexdigest()
