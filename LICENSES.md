# Licences

| item | source | licence | in git |
|---|---|---|---|
| This repository's code | written for this package | Apache-2.0 | yes |
| C-Fast-FoundationStereo checkpoint | `nvidia/c-fast-foundationstereo` @ `c71bfc0e017e140d41453d7da632cd5dd6208171` (`model_best_bp2_serialize.pth`) | NVIDIA Open Model Agreement | no (downloaded at serve time) |
| fp32 / bf16 reference used for the gates | NVIDIA TAO `tao-pytorch` @ `e57dec31220b2a2c45eaeabd2d91e982fe71f3bb` (`cv/depth_net/model/stereo_depth`) | Apache-2.0 | no (checked out separately) |
| ETH3D two-view training scenes (evaluation only) | [eth3d.net](https://www.eth3d.net/) | CC BY-NC-SA 4.0 | no |
| Synthetic sample pair | rendered by `code/scripts/make_samples.py` | Apache-2.0 | yes |
| tt-metal | v0.81.0-rc1 `18b718f8` | Apache-2.0 | no (imported, unmodified) |

Evaluated on scenes from the ETH3D stereo benchmark (https://www.eth3d.net/), CC BY-NC-SA; no ETH3D images are redistributed.
