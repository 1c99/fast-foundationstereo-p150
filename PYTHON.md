# Python API

```python
import numpy as np
from PIL import Image
from tt_ffs.api import FastFoundationStereo

m = FastFoundationStereo.from_pretrained(backend="tt", profile="accurate")
left = np.asarray(Image.open("left.png").convert("RGB"))       # rectified pair, same size, uint8
right = np.asarray(Image.open("right.png").convert("RGB"))
out = m.predict(left, right)
out.disparity          # float32 [h, w], pixels, over out.window = (y0, x0, h, w) of the input
out.depth(fx, baseline)  # fx * baseline / disparity, in the baseline's unit; inf where disparity <= 0
m.close()
```

| argument | env | values | default |
| --- | --- | --- | --- |
| `backend` | `FFS_BACKEND` | `tt` (p150), `cpu_fp32` (fp32 CPU backend) | `tt` |
| `profile` | `FFS_PROFILE` | `accurate`, `fast` | `accurate` |
| `weights_path` | `FFS_WEIGHTS_PATH` | a local `model_best_bp2_serialize.pth` (sha256-checked) | download the pinned Hub revision |
| `trace` | | capture the forward as one metal trace at start | `True` |

The network runs at a fixed 480 x 640: a larger pair is centre-cropped, a smaller one edge-padded on the bottom and
right, never resampled, so disparities stay in pixels of the input. Max disparity 192 px, 8 refinement iterations.
Every stage runs on the p150 with `backend="tt"`; the host only decodes, crops and normalises the images and reads
back the disparity.
