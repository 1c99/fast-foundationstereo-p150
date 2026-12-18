"""The upstream fp32 reference: NVIDIA TAO's Apache-2.0 FastFoundationStereo, loaded from a pinned checkout.

    FFS_TAO_ROOT=<tao-pytorch checkout at TAO_COMMIT>   (sparse: cv/depth_net/model/stereo_depth, cv/backbone_v2)

The checkout is imported without running its package `__init__` files, which pull training-only dependencies
(Lightning, fvcore, the mono-depth ViT). The handful of names the model files import from those packages and never
call at inference are answered by inert stand-ins. Nothing from TAO is copied into this repository.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import torch
from torch import nn

TAO_COMMIT = "e57dec31220b2a2c45eaeabd2d91e982fe71f3bb"
PKG = "nvidia_tao_pytorch"
SD = f"{PKG}.cv.depth_net.model.stereo_depth"


class _Registry:
    def register(self, *a, **k):
        return lambda f: f


def _inert(name: str) -> type:
    return type(name, (nn.Module,), {})


STANDINS = {
    f"{PKG}.core.utils.ptm_utils": {"load_pretrained_weights": lambda *a, **k: None},
    f"{PKG}.core.distributed.comm": {"get_global_rank": lambda: 0},
    f"{PKG}.core.tlt_logging": {"logging": logging},
    f"{PKG}.cv.depth_net.model.mono_depth.pl_mono_model": {"MonoDepthNetPlModel": _inert("MonoDepthNetPlModel")},
    f"{PKG}.cv.depth_net.model.mono_depth.depth_anything_v2.dpt": {
        "RelativeDepthAnythingV2": _inert("RelativeDepthAnythingV2")},
    f"{PKG}.cv.backbone_v2": {"BACKBONE_REGISTRY": _Registry()},
}


class _AnyAttr(types.ModuleType):
    """`omegaconf` stand-in: the checkpoint pickles its run args as an OmegaConf node, which no tensor needs."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (nn.Module,), {"__module__": self.__name__})
        setattr(self, name, cls)
        return cls


class _OmegaFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] != "omegaconf":
            return None
        spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        spec.submodule_search_locations = []
        return spec

    def create_module(self, spec):
        return _AnyAttr(spec.name)

    def exec_module(self, module):
        pass


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Packages under the TAO root become bare namespace modules; leaf modules load from their real files."""

    def __init__(self, root: Path):
        self.root = root

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] != PKG:
            return None
        rel = self.root / Path(*fullname.split("."))
        if fullname in STANDINS or rel.is_dir() or not rel.with_suffix(".py").is_file():
            spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            spec.submodule_search_locations = [str(rel)] if rel.is_dir() else []
            return spec
        return importlib.util.spec_from_file_location(fullname, rel.with_suffix(".py"))

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__dict__.update(STANDINS.get(module.__name__, {}))


def install(root: Path | None = None) -> Path:
    root = Path(root or os.environ.get("FFS_TAO_ROOT", ""))
    if not (root / PKG).is_dir():
        raise SystemExit("set FFS_TAO_ROOT to a tao-pytorch checkout")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != TAO_COMMIT:
        raise SystemExit(f"tao-pytorch is at {head}, the reference is pinned to {TAO_COMMIT}")
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder(root))
        if importlib.util.find_spec("omegaconf") is None:
            sys.meta_path.append(_OmegaFinder())
    return root


class Cfg(dict):
    """The attribute-and-item view of a config that the TAO model reads; a missing field is an error."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


def bp2_config(max_disp: int = 192, iters: int = 8, normalize: bool = True) -> Cfg:
    """TAO's production spec for the bp2 checkpoint (experiment_specs/experiment_fast_foundation_stereo.yaml)."""
    return Cfg(
        encoder="vitl", hidden_dims=[128], n_gru_layers=1, corr_radius=4, corr_levels=2, n_downsample=2,
        max_disparity=max_disp, valid_iters=iters, train_iters=22, volume_dim=28, cv_group=8, concat_channel=24,
        mixed_precision=False, gwc_feature_normalize=normalize, low_memory=False,
        motion_encoder_widths=[56, 96, 16, 12], motion_encoder_final=48, gru_hidden=60,
        gru_gating_conv_widths=[100, 168], disp_head_input_dim=60, disp_head_intermediate=36,
        disp_head_pwconv1_widths=[212, 244], mask_widths=[32, 16], stem_2_widths=[12, 16],
        spx_2_gru_widths=[16, 12, 16, 24], spx_gru_out=9, classifier_mid=14, cnet_conv04_widths=[60, 48],
        cam_mid_channels=8, cost_agg_conv_patch_padding=[0, 0, 0],
        stereo_backbone=Cfg(edgenext_pretrained_path="", depth_anything_v2_pretrained_path="", use_bn=False,
                            use_clstoken=False),
    )


def build(ckpt: Path, cfg: Cfg) -> tuple[nn.Module, dict]:
    """The TAO model with the checkpoint loaded by TAO's own loader, in eval mode, fp32."""
    install()
    from importlib import import_module

    ffs = import_module(f"{SD}.fast_foundation_stereo.fast_foundation_stereo")
    ckpt_utils = import_module(f"{SD}.fast_foundation_stereo.ckpt_utils")
    model = ffs.FastFoundationStereo(cfg).eval()
    report = ckpt_utils.load_ffs_pretrained(model, str(ckpt))
    return model, report


def _cast_floats(obj, dtype):
    if torch.is_tensor(obj) and obj.is_floating_point():
        return obj.to(dtype)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast_floats(o, dtype) for o in obj)
    return obj


def to_bf16(model: nn.Module) -> nn.Module:
    """`model.to(bfloat16)`. Upstream builds some tensors in fp32 on purpose (the Fourier position code, the geometry
    lookup, the running disparity) and relies on CUDA autocast to cast them back at the next layer; on the CPU every
    layer with weights casts its floating inputs to its weight dtype instead."""
    model.to(torch.bfloat16)
    for m in model.modules():
        w = getattr(m, "weight", None)
        if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and not list(m.children()):
            m.register_forward_pre_hook(lambda mod, args: _cast_floats(args, torch.bfloat16))
    for m in (model.update_block, model.spx_2_gru):
        m.register_forward_pre_hook(lambda mod, args: _cast_floats(args, torch.bfloat16))
    return model


STAGES = ("feat_x4", "feat_x8", "feat_x16", "feat_x32", "volume", "logits", "init_disp",
          "disp_q_it1", "disp_q_it4", "disp_q_it8", "disp")


class Taps:
    """Stage outputs of one forward, recorded by hooks on the TAO modules."""

    def __init__(self, model: nn.Module, max_disp4: int):
        self.out: dict[str, torch.Tensor] = {}
        self._it = 0
        self._d4 = max_disp4
        self._h = [
            model.feature.register_forward_hook(self._feature),
            model.corr_feature_att[0].register_forward_pre_hook(self._volume),
            model.classifier.register_forward_hook(self._logits),
            model.update_block.register_forward_hook(self._update),
        ]

    def _feature(self, mod, args, out):
        for name, t in zip(("feat_x4", "feat_x8", "feat_x16", "feat_x32"), out[0]):
            self.out[name] = t.detach().float().clone()

    def _volume(self, mod, args):
        self.out["volume"] = args[0].detach().float().clone()

    def _logits(self, mod, args, out):
        logits = out.squeeze(1)
        self.out["logits"] = logits.detach().float().clone()
        prob = torch.softmax(logits, dim=1)
        disp_values = torch.arange(0, self._d4, dtype=prob.dtype).reshape(1, self._d4, 1, 1)
        self.out["init_disp"] = torch.sum(prob * disp_values, 1, keepdim=True).detach().float().clone()

    def _update(self, mod, args, out):
        self._it += 1
        disp = args[3].float() + out[2].float()
        if f"disp_q_it{self._it}" in STAGES:
            self.out[f"disp_q_it{self._it}"] = disp.detach().clone()

    def close(self):
        for h in self._h:
            h.remove()


@torch.no_grad()
def run(model: nn.Module, left: torch.Tensor, right: torch.Tensor, iters: int, max_disp4: int,
        dtype=torch.float32) -> dict[str, torch.Tensor]:
    """One forward on normalised (1, 3, H, W) tensors; every stage tap as fp32."""
    taps = Taps(model, max_disp4)
    try:
        disp = model(left.to(dtype), right.to(dtype), iters=iters, test_mode=True)
    finally:
        taps.close()
    taps.out["disp"] = disp.detach().float().clone()
    return taps.out
