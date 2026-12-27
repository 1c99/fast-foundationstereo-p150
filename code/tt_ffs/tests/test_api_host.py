import os

import numpy as np
import pytest

from tt_ffs.api import FastFoundationStereo, StereoOutput
from tt_ffs.config import WEIGHTS_REVISION


def test_depth_from_disparity():
    out = StereoOutput(np.array([[2.0, 0.0], [4.0, -1.0]], np.float32), (0, 0, 2, 2))
    z = out.depth(fx=100.0, baseline=0.5)
    assert z[0, 0] == pytest.approx(25.0) and z[1, 0] == pytest.approx(12.5)
    assert np.isinf(z[0, 1]) and np.isinf(z[1, 1])


def test_default_revision_is_pinned():
    assert FastFoundationStereo.DEFAULT_REVISION == WEIGHTS_REVISION and len(WEIGHTS_REVISION) == 40


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError):
        FastFoundationStereo({}, "gpu", "accurate")


@pytest.mark.skipif(not os.environ.get("FFS_CKPT"), reason="needs FFS_CKPT (the bp2 checkpoint)")
def test_cpu_backend_on_shipped_sample_matches_reference():
    from PIL import Image

    from tt_ffs.samples import DIR, load_reference

    ref = load_reference()
    m = FastFoundationStereo.from_pretrained(backend="cpu_fp32", weights_path=os.environ["FFS_CKPT"])
    left, right = (np.asarray(Image.open(DIR / f"synthetic_{s}.png").convert("RGB")) for s in ("left", "right"))
    d = m.predict(left, right).disparity
    grid = d.reshape(30, 16, 40, 16).mean(axis=(1, 3))
    assert np.abs(grid - np.asarray(ref["disparity_grid_16x16_mean"])).max() < 1e-3


def test_default_profile_is_fast(monkeypatch):
    """`fast` is the release default wherever the code reads one (profile table, API fallback)."""
    import inspect

    from tt_ffs.tt.profiles import DEFAULT_PROFILE, PROFILES

    assert DEFAULT_PROFILE == "fast"
    assert PROFILES["fast"].front == "bf16" and PROFILES["accurate"].front == "split"
    seen = []
    monkeypatch.delenv("FFS_PROFILE", raising=False)
    monkeypatch.setattr(FastFoundationStereo, "__init__", lambda self, sd, backend, profile, **kw: seen.append(profile))
    monkeypatch.setattr("tt_ffs.weights.load_state_dict", lambda path: {})
    FastFoundationStereo.from_pretrained(backend="cpu_fp32", weights_path="unused")
    assert seen == ["fast"]
    assert "DEFAULT_PROFILE" in inspect.getsource(FastFoundationStereo.from_pretrained)
