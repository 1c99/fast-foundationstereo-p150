# Serving

## Host run

```bash
pip install -e '.[server]'                      # plus tt-metal v0.81.0-rc1 (18b718f8) with ttnn for the tt backend
export FFS_BACKEND=tt FFS_PROFILE=accurate
python -m uvicorn tt_ffs.server.app:app --port 20000
python code/tt_ffs/server/smoke_test.py --url http://localhost:20000 --wait 900 --expect-backend tt
```

`FFS_BACKEND=cpu_fp32` serves the fp32 CPU backend (no device; a few seconds per pair).

## Container

```bash
tt-model package --container tt-model.yaml --out out
bash code/scripts/container_smoke.sh out/fast-foundationstereo-p150 20000 --profile accurate
```

## HTTP contract

| route | request | response |
| --- | --- | --- |
| `GET /health`, `GET /v1/health` | | `status` (`starting`, `ok`, `error`), `backend`, `profile` |
| `GET /info` | | `model`, `backend`, `profile`, `hardware`, `weights`, `settings` (480 x 640, 192 max disparity, 8 iterations), `boot_ms` |
| `POST /predict` | `{"left": <base64 PNG or JPEG>, "right": <same size>, "fx": f, "baseline": b}` (`fx`, `baseline` optional, together) | `disparity_png16` (base64 16-bit PNG, value = disparity * `disparity_scale`), `disparity_stats`, `window`, `depth_stats` when calibrated, `timing_ms` |

Errors: 400 for undecodable base64 or images, images of different sizes, a side over 4096 px, or only one of
`fx` / `baseline`; 413 for a body over the size limit; 422 for unknown fields; 503 while starting or with 4 requests
in progress; 500 with the detail when inference fails or returns a non-finite value.

## Environment

| variable | meaning | default |
| --- | --- | --- |
| `FFS_BACKEND` | `tt` or `cpu_fp32` | `tt` |
| `FFS_PROFILE` | `accurate` or `fast` | `accurate` |
| `FFS_WEIGHTS_PATH` | a local `model_best_bp2_serialize.pth` instead of the Hub download (sha256-checked) | unset |
| `TT_WEIGHTS_REVISION` | the weights commit (the launcher's `TT_MODEL_WEIGHTS_REVISION` wins) | the pinned commit |
| `TT_DISPATCH_CORE_TYPE` | `auto`, `worker` or `eth` | `auto` (worker on the pinned tt-metal) |
| `TT_MESH_SHAPE` | `1x1` only | `1x1` |
