"""The figures the release pages take from quiet-2026-12-27/run.json are the ones in the run's own files."""
import json
import re
from pathlib import Path

E = Path(__file__).resolve().parents[3] / "packaging/evidence/p150/wavefive-r7-9700x/"
Q = E / "quiet-2026-12-27"


def rows():
    out = {}
    for line in (Q / "v2.score.log").read_text().splitlines():
        m = re.fullmatch(r"(PASS|FAIL)\s+(\S+)\s+dev (\S+) bf16 (\S+) bound (\S+)", line)
        if m:
            out[m[2]] = (m[1], float(m[3]), float(m[4]), float(m[5]))
    return out


def test_speeds_are_the_summary_lines():
    run = json.loads((Q / "run.json").read_text())
    text = (Q / "speed.summary.device.txt").read_text()
    found = re.findall(r"(?m)^(fast|accurate) +(old|new): device_ms (\S+)  end_to_end_ms (\S+) ", text)
    assert len(found) == 4
    for profile, side, device, total in found:
        key = "release" if side == "new" else "before"
        assert run["speed"][profile][key] == {"device_ms": float(device), "end_to_end_ms": float(total)}


def test_rows_and_counts():
    run = json.loads((Q / "run.json").read_text())
    got = rows()
    for profile in ("fast", "accurate"):
        mine = [v for k, v in got.items() if k.startswith(profile + "/")]
        assert run["seen"][profile] == {"rows": len(mine), "pass": sum(v[0] == "PASS" for v in mine)}
    failing = [k for k, v in got.items() if v[0] == "FAIL"]
    assert failing == ["fast/heldout/disp_pcc"]
    _, dev, bf16, bound = got[failing[0]]
    assert run["default_fail"] == {"device": dev, "ref_bf16": bf16, "bound": bound}


def test_default_rows_equal_release_030_default():
    """`fast` now has the settings release 0.3.0 called `accurate`: all 28 values are the ones of its rerun."""
    old = json.loads((E / "round2-2026-12-22/cleanroom-v2/results.json").read_text())["rows"]
    old = {r["key"].replace("accurate/", "fast/", 1): r["device"] for r in old if r["key"].startswith("accurate/")}
    assert len(old) == 28
    assert {k: v[1] for k, v in rows().items() if k.startswith("fast/")} == old


def test_fresh_check_counts():
    run = json.loads((Q / "run.json").read_text())
    got = json.loads((E / "prereg-fast-fresh-2026-12-26/results.json").read_text())["rows"]
    for profile, tag in (("fast", "dev.fast_fix"), ("accurate", "dev.accurate_fix")):
        mine = got[f"{tag}.fresh_a"] + got[f"{tag}.fresh_b"]
        assert run["fresh"][profile] == {"rows": len(mine), "pass": sum(r["verdict"] == "PASS" for r in mine)}
