"""End to end on the p150: the S5 disparity rows of both splits, per profile, against the frozen thresholds of
test_e2e_device.gates.json (the pre-registered v2 bounds). Needs ttnn, a p150, FFS_CKPT, FFS_ETH3D and the v2
references under eval/cache/v2 (code/scripts/make_refs.py)."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GATES_FILE = Path(__file__).with_suffix(".gates.json")
NEEDS = ("FFS_CKPT", "FFS_ETH3D")

pytestmark = [pytest.mark.device,
              pytest.mark.skipif(any(not os.environ.get(k) for k in NEEDS) or not GATES_FILE.is_file() or
                                 not (ROOT / "eval" / "cache" / "v2").is_dir(),
                                 reason=f"needs {NEEDS}, the frozen gates and the v2 references")]


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("ttnn")
    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        yield dev


@pytest.mark.parametrize("profile", ["accurate", "fast"])
@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_disparity_rows_within_frozen_bounds(device, profile, split):
    sys.path.insert(0, str(ROOT / "code" / "scripts"))
    import cleanroom_v2 as cr
    from safetensors.torch import load_file

    from tt_ffs import metrics, weights
    from tt_ffs.config import DEFAULT
    from tt_ffs.model import FFSNetwork
    from tt_ffs.tt.ops import TTOps

    ops = TTOps(device, profile)
    model = FFSNetwork(weights.load_state_dict(Path(os.environ["FFS_CKPT"])), ops, DEFAULT)
    outs, _, _ = cr.run_split(model, ops, split)
    meta = json.loads(cr.META.read_text())[split]
    valid = metrics.valid_mask([(w[2], w[3]) for w in meta["windows"]],
                               (len(meta["windows"]), 1, DEFAULT.height, DEFAULT.width))
    ref = load_file(str(cr.CACHE / f"{split}.fp32.disp.safetensors"))["out"]
    rows = metrics.disparity_rows(outs["disp"], ref, valid)
    doc = json.loads(GATES_FILE.read_text())
    gates = doc["gates"]
    known = {**doc.get("known_failures", {}).get(doc["default_profile"], {}),
             **doc.get("known_failures", {}).get(profile, {})}
    bad = []
    for metric, v in rows.items():
        key = f"{split}.{metric}"
        g = gates.get(key) or known[key]
        ok = v >= g["threshold"] if g["direction"] == "min" else v <= g["threshold"]
        if not ok and key not in known:
            bad.append(f"{metric} {v:.6g} vs {g['direction']} {g['threshold']:.6g}")
    assert not bad, bad
    if any(k.startswith(f"{split}.") for k in known):
        pytest.xfail(f"recorded v2 failures of {profile}: {sorted(k for k in known if k.startswith(split))}")
