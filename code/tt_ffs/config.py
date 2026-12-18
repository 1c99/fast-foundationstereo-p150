"""Fixed facts of the C-Fast-FoundationStereo bp2 checkpoint and of the device input size."""

from dataclasses import dataclass

WEIGHTS_REPO = "nvidia/c-fast-foundationstereo"
WEIGHTS_REVISION = "c71bfc0e017e140d41453d7da632cd5dd6208171"
WEIGHTS_FILE = "model_best_bp2_serialize.pth"
WEIGHTS_SHA256 = "7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FFSConfig:
    """Run settings of the bp2 checkpoint. The pickled args say max_disp 416, but the checkpoint was trained with 192;
    416 doubles the cost volume and shifts disparities out of the trained range."""
    height: int = 480
    width: int = 640
    max_disp: int = 192
    iters: int = 8
    cv_group: int = 8
    corr_levels: int = 2
    corr_radius: int = 4
    gwc_normalize: bool = True

    @property
    def disp4(self) -> int:
        return self.max_disp // 4

    @property
    def h4(self) -> int:
        return self.height // 4

    @property
    def w4(self) -> int:
        return self.width // 4


DEFAULT = FFSConfig()
