"""Read the bp2 checkpoint into a flat state dict without the research source tree.

The checkpoint pickles a whole `nn.Module` whose classes live in modules (`core.*`, `Utils`) this package does not
have. The unpickler below answers every such class with an empty `nn.Module` subclass; unpickling restores each
module's `_parameters`, `_buffers` and `_modules`, which is all `state_dict()` reads. The file is sha256-checked
before it is unpickled, because unpickling runs code chosen by the file.
"""

from __future__ import annotations

import hashlib
import pickle
import types
from pathlib import Path

import torch
from torch import nn

from .config import WEIGHTS_FILE, WEIGHTS_REPO, WEIGHTS_REVISION, WEIGHTS_SHA256

# timm: the checkpoint pickles three timm classes (EdgeNeXt and two layers). The served image has no timm, and the
# stubbed load gives the same 722 tensors bit for bit as a load through timm.
FOREIGN_ROOTS = ("core", "Utils", "foundation_stereo_ori", "depth_anything", "dinov2", "dpt", "omegaconf", "timm")
_STUBS: dict[tuple[str, str], type] = {}


def _stub(module: str, name: str) -> type:
    key = (module, name)
    if key not in _STUBS:
        _STUBS[key] = type(name, (nn.Module,), {"__module__": module})
    return _STUBS[key]


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.split(".", 1)[0] in FOREIGN_ROOTS:
            return _stub(module, name)
        return super().find_class(module, name)


_pickle_module = types.ModuleType("tt_ffs_pickle")
_pickle_module.Unpickler = _Unpickler
_pickle_module.load = lambda f, **kw: _Unpickler(f, **kw).load()
_pickle_module.__dict__.update({k: getattr(pickle, k) for k in ("UnpicklingError", "HIGHEST_PROTOCOL")})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_state_dict(path: Path, *, expect_sha256: str | None = WEIGHTS_SHA256) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors under their original names, fp32 on CPU."""
    path = Path(path)
    if expect_sha256 is not None:
        got = sha256(path)
        if got != expect_sha256:
            raise ValueError(f"{path.name}: sha256 {got} is not the pinned {expect_sha256}")
    obj = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_pickle_module)
    sd = obj.state_dict() if isinstance(obj, nn.Module) else obj
    return {k: v for k, v in sd.items()}


def fetch(revision: str = WEIGHTS_REVISION, local_dir: str | None = None) -> Path:
    """Download the pinned checkpoint file from the Hub (or reuse the cache) and return its path."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE, revision=revision, local_dir=local_dir))
