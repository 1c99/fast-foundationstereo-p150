"""ASGI app of fast-foundationstereo-p150, served by tt-model-manager as `kind: tt-dit-server`:

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_ffs.server.app:app

Importing this module reads no environment, opens no device and downloads nothing. The lifespan builds the model
with `FastFoundationStereo.from_pretrained()` (weights, device, trace capture), so uvicorn's `Application startup
complete` means ready. A startup failure raises and uvicorn exits non-zero; there is no fallback to another backend.
`POST /predict` decodes both images, then runs the model under one lock (batch 1, one chip). At most MAX_PENDING
calls are admitted at once (the rest get 503).
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import re
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from tt_ffs import PACKAGE_REPO, __version__
from tt_ffs._vendor.tt_med_common.server import BodyLimit, decode_base64

MODEL_NAME = "fast-foundationstereo-p150"
TASK = "stereo disparity (and depth) from a rectified RGB pair"
SOURCE = {"repo": PACKAGE_REPO, "license": "Apache-2.0"}
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_BODY_BYTES = 2 * ((MAX_IMAGE_BYTES + 2) // 3 * 4) + 64 * 1024
MAX_PENDING = 4
MAX_SIDE = 4096
DISP_PNG_SCALE = 64     # uint16 PNG value = round(disparity * 64); 192 px of disparity is 12288


def parse_mesh_shape(text: str) -> tuple[int, ...]:
    """'1x1', '(1, 1)' and '1,1' all mean (1, 1)."""
    nums = re.findall(r"\d+", text or "")
    if not nums:
        raise ValueError(f"bad mesh shape {text!r}")
    return tuple(int(n) for n in nums)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: str
    right: str
    fx: float | None = Field(default=None, gt=0)
    baseline: float | None = Field(default=None, gt=0)
    return_disparity: bool = True


def _default_factory():
    from tt_ffs.api import FastFoundationStereo

    return FastFoundationStereo.from_pretrained()


class State:
    def __init__(self) -> None:
        self.model: Any = None
        self.status = "starting"
        self.error: str | None = None
        self.boot_ms: float | None = None
        self.lock = threading.Lock()
        self.pending = 0
        self.pending_lock = threading.Lock()
        self.model_factory: Callable[[], Any] = _default_factory
        self.mesh_shape: tuple[int, ...] = (1, 1)


def decode_image(b64: str, field: str):
    """base64 PNG / JPEG -> (H, W, 3) uint8 RGB; 400 for an undecodable or oversized image."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    raw = decode_base64(b64, MAX_IMAGE_BYTES, field)
    try:
        img = Image.open(io.BytesIO(raw))
        if max(img.size) > MAX_SIDE:
            raise HTTPException(400, f"{field}: {img.size[0]}x{img.size[1]}, the largest side allowed is {MAX_SIDE}")
        return np.asarray(img.convert("RGB"))
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"{field}: not a decodable image ({e})") from None


def encode_disparity_png(disp) -> str:
    import numpy as np
    from PIL import Image

    q = np.clip(np.rint(disp.astype(np.float64) * DISP_PNG_SCALE), 0, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(q).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def create_app() -> FastAPI:
    state = State()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        state.mesh_shape = parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        if state.mesh_shape != (1, 1):
            state.status, state.error = "error", f"TT_MESH_SHAPE {state.mesh_shape}: this package runs on one chip (1x1)"
            raise RuntimeError(state.error)
        t0 = time.perf_counter()
        try:
            state.model = state.model_factory()
        except BaseException as e:
            state.status, state.error = "error", f"{type(e).__name__}: {e}"
            raise
        state.boot_ms = round((time.perf_counter() - t0) * 1000, 1)
        state.status = "ok"
        try:
            yield
        finally:
            with state.lock:
                model, state.model = state.model, None
                state.status = "starting"
                if model is not None:
                    model.close()

    app = FastAPI(title=MODEL_NAME, version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit, limit=MAX_BODY_BYTES)
    app.state.ffs = state

    async def health() -> dict:
        m = state.model
        return {"status": state.status, "model": MODEL_NAME, "backend": getattr(m, "backend", None),
                "profile": getattr(m, "profile", None), "error": state.error}

    @app.get("/")
    async def root() -> dict:
        return {"model": MODEL_NAME, "routes": ["GET /", "GET /health", "GET /v1/health", "GET /info",
                                                 "GET /v1/models", "POST /predict"]}

    app.get("/health")(health)
    app.get("/v1/health")(health)

    @app.get("/info")
    async def info() -> dict:
        m = state.model
        backend = getattr(m, "backend", None)
        cfg = getattr(m, "cfg", None)
        return {"model": MODEL_NAME, "version": __version__, "task": TASK, "status": state.status,
                "backend": backend, "profile": getattr(m, "profile", None),
                "hardware": "p150" if backend == "tt" else ("cpu" if backend else None),
                "weights": {"repo": "nvidia/c-fast-foundationstereo",
                            "revision": getattr(m, "DEFAULT_REVISION", None)},
                "mesh_shape": "x".join(map(str, state.mesh_shape)),
                "input": ("a rectified left/right RGB pair of the same size (PNG / JPEG, base64); centre-cropped "
                          "or edge-padded to 480 x 640 without resampling"),
                "settings": None if cfg is None else {"height": cfg.height, "width": cfg.width,
                                                      "max_disparity": cfg.max_disp, "iterations": cfg.iters},
                "output": f"disparity in pixels as a 16-bit PNG (value = disparity * {DISP_PNG_SCALE}) over the "
                          "window of the left image it covers; depth statistics when fx and baseline are given",
                "boot_ms": state.boot_ms, "source": SOURCE, "error": state.error}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": "nvidia/c-fast-foundationstereo", "object": "model",
                                            "owned_by": PACKAGE_REPO.split("/")[0]}]}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        t_all = time.perf_counter()
        if state.model is None:
            raise HTTPException(503, f"model not ready (status {state.status})")
        if (req.fx is None) != (req.baseline is None):
            raise HTTPException(400, "fx and baseline go together")
        with state.pending_lock:
            if state.pending >= MAX_PENDING:
                raise HTTPException(503, f"busy: {state.pending} requests in progress, limit {MAX_PENDING}; retry")
            state.pending += 1
        try:
            return _predict(req, t_all)
        finally:
            with state.pending_lock:
                state.pending -= 1

    def _predict(req: PredictRequest, t_all: float) -> dict:
        import numpy as np

        t0 = time.perf_counter()
        left, right = decode_image(req.left, "left"), decode_image(req.right, "right")
        if left.shape != right.shape:
            raise HTTPException(400, f"left {left.shape[1]}x{left.shape[0]} and right "
                                     f"{right.shape[1]}x{right.shape[0]} differ in size")
        decode_ms = round((time.perf_counter() - t0) * 1000, 3)
        t0 = time.perf_counter()
        with state.lock:
            lock_wait_ms = round((time.perf_counter() - t0) * 1000, 3)
            if state.model is None:
                raise HTTPException(503, "model is shutting down")
            try:
                out = state.model.predict(left, right)
            except Exception as e:  # noqa: BLE001 -- the detail is the API's error report
                raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}") from None
        d = out.disparity
        if not np.isfinite(d).all():
            raise HTTPException(500, "non-finite output: disparity")
        body = {"model": MODEL_NAME, "backend": state.model.backend, "profile": state.model.profile,
                "image": {"height": int(left.shape[0]), "width": int(left.shape[1])},
                "window": dict(zip(("y0", "x0", "height", "width"), map(int, out.window))),
                "disparity_stats": {"min": float(d.min()), "max": float(d.max()), "mean": float(d.mean()),
                                    "median": float(np.median(d))}}
        if req.return_disparity:
            body["disparity_png16"] = encode_disparity_png(d)
            body["disparity_scale"] = DISP_PNG_SCALE
        if req.fx is not None:
            z = out.depth(req.fx, req.baseline)
            fin = z[np.isfinite(z)]
            body["depth_stats"] = {"unit": "the baseline's unit", "valid_fraction": float(fin.size / z.size),
                                   "median": float(np.median(fin)) if fin.size else None,
                                   "min": float(fin.min()) if fin.size else None,
                                   "max": float(fin.max()) if fin.size else None}
        body["timing_ms"] = {"decode": decode_ms, "lock_wait": lock_wait_ms,
                             **{k: round(v, 3) for k, v in out.timing_ms.items()},
                             "request_total": round((time.perf_counter() - t_all) * 1000, 3)}
        return body

    return app


app = create_app()
