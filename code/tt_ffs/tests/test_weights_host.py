import io
import sys

from torch import nn

from tt_ffs import weights

# The module roots the pinned checkpoint pickles besides torch, numpy and the standard library.
CHECKPOINT_ROOTS = ("core", "foundation_stereo_ori", "omegaconf", "timm")


def test_every_foreign_class_of_the_checkpoint_loads_as_a_stub_without_its_package(monkeypatch):
    for root in CHECKPOINT_ROOTS:
        monkeypatch.setitem(sys.modules, root, None)   # the package is not installed, as in the served image
        data = f"c{root}.models.edgenext\nEdgeNeXt\n.".encode()   # pickle GLOBAL opcode, then STOP
        cls = weights._Unpickler(io.BytesIO(data)).load()
        assert issubclass(cls, nn.Module) and cls.__module__ == f"{root}.models.edgenext", root
