import base64
import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from tt_ffs.api import StereoOutput
from tt_ffs.server import app as appmod
from tt_ffs.server.smoke_test import block_means, read_png16, tiny_png


class FakeModel:
    backend, profile, DEFAULT_REVISION = "cpu_fp32", "accurate", "x"

    class cfg:
        height, width, max_disp, iters = 480, 640, 192, 8

    def predict(self, left, right):
        h, w = left.shape[:2]
        d = np.tile(np.linspace(1, 50, w, dtype=np.float32), (h, 1))
        return StereoOutput(d, (0, 0, h, w), {"model": 1.0})

    def close(self):
        pass


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def client():
    app = appmod.create_app()
    app.state.ffs.model_factory = FakeModel
    with TestClient(app) as c:
        yield c


def test_predict_returns_disparity_png_and_depth(client):
    img = np.zeros((32, 48, 3), np.uint8)
    r = client.post("/predict", json={"left": png(img), "right": png(img), "fx": 100.0, "baseline": 0.1})
    assert r.status_code == 200, r.text
    body = r.json()
    w, h, vals = read_png16(base64.b64decode(body["disparity_png16"]))
    assert (w, h) == (48, 32)
    assert vals[47] == round(50 * body["disparity_scale"])
    assert body["depth_stats"]["min"] == pytest.approx(100 * 0.1 / 50)


def test_mismatched_sizes_and_half_calibration_are_400(client):
    img = np.zeros((32, 48, 3), np.uint8)
    assert client.post("/predict", json={"left": png(img), "right": base64.b64encode(tiny_png()).decode()}).status_code == 400
    assert client.post("/predict", json={"left": png(img), "right": png(img), "fx": 1.0}).status_code == 400
    assert client.post("/predict", json={"left": "!!", "right": png(img)}).status_code == 400


def test_info_reports_backend_and_profile(client):
    info = client.get("/info").json()
    assert (info["backend"], info["profile"], info["hardware"]) == ("cpu_fp32", "accurate", "cpu")


def test_parse_mesh_shape():
    p = appmod.parse_mesh_shape
    assert p("1x1") == p("(1, 1)") == p("1,1") == (1, 1)


def test_block_means_of_constant_png():
    assert block_means(32, 16, [64] * (32 * 16), 64) == [[1.0, 1.0]]
