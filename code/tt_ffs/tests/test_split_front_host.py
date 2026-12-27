import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("diag_split_front", Path(__file__).resolve().parents[2] / "scripts/diag_split_front.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_split_reconstructs_fp32():
    x = torch.tensor([1.003, -17.13, 0.0001234, 0.0])
    hi, lo = module.split_bf16(x)
    torch.testing.assert_close(hi + lo, x, rtol=2e-5, atol=1e-9)
    assert torch.equal(hi, x.bfloat16().float())


def test_three_product_linear_bias_and_activation():
    x = torch.tensor([[1.01, -0.123], [-2.13, 0.45]])
    w = torch.tensor([[0.73, 1.12], [-0.56, 0.89]])
    b = torch.tensor([0.3, -0.2])
    result = module.SplitFrontOps().linear(w, b, act="relu")(x)
    xh, xl = module.split_bf16(x)
    wh, wl = module.split_bf16(w)
    expected = torch.relu(F.linear(xh, wh, b) + F.linear(xh, wl) + F.linear(xl, wh))
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result, torch.relu(F.linear(x, w, b)), rtol=2e-5, atol=2e-5)


def test_device_parts_split_only_backbone_layers():
    x = torch.tensor([[1.01, -0.123], [-2.13, 0.45]])
    w = torch.tensor([[0.73, 1.12], [-0.56, 0.89]])
    ops = module.SplitFrontOps(parts="device")
    front = ops.linear(w, None)
    ops.begin("refine")
    context = ops.linear(w, None)
    xh, xl = module.split_bf16(x)
    wh, wl = module.split_bf16(w)
    torch.testing.assert_close(front(x), F.linear(xh, wh) + F.linear(xh, wl) + F.linear(xl, wh))
    assert torch.equal(context(x), F.linear(x, w))
