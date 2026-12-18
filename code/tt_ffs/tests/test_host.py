import numpy as np
import pytest
import torch

from tt_ffs import metrics
from tt_ffs.host import preprocess


def test_fit_crops_larger_images_centred_without_resampling():
    img = np.arange(500 * 700, dtype=np.int64).reshape(500, 700)
    win = preprocess.window(500, 700, 480, 640)
    assert (win.y0, win.x0, win.h, win.w) == (10, 30, 480, 640)
    np.testing.assert_array_equal(preprocess.fit(img, win, 480, 640), img[10:490, 30:670])


def test_fit_pads_smaller_images_bottom_right_with_edge_values():
    img = np.random.default_rng(0).integers(0, 255, (435, 711, 3), dtype=np.uint8)
    win = preprocess.window(435, 711, 480, 640)
    out = preprocess.fit(img, win, 480, 640)
    assert out.shape == (480, 640, 3) and (win.h, win.w) == (435, 640)
    np.testing.assert_array_equal(out[:435], img[:, 35:675])
    np.testing.assert_array_equal(out[479], out[434])


def test_prepare_rejects_mismatched_pair():
    with pytest.raises(ValueError):
        preprocess.prepare(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 5, 3), np.uint8), 4, 4)


def test_normalize_is_imagenet():
    x = torch.full((1, 3, 1, 1), 255.0)
    y = preprocess.normalize(x).reshape(3)
    torch.testing.assert_close(y, torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]))


def test_disparity_rows_ignore_padding_and_count_agreement():
    ref = torch.zeros(1, 1, 2, 4)
    ref[0, 0, :, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    dev = ref.clone()
    dev[0, 0, 0, 0] += 2.0
    dev[0, 0, :, 2:] = 100.0
    valid = metrics.valid_mask([(2, 2)], ref.shape)
    rows = metrics.disparity_rows(dev, ref, valid)
    assert rows["disp_1px_agreement"] == 0.75 and rows["disp_3px_agreement"] == 1.0


def test_pcc_of_identical_tensors_is_one():
    t = torch.randn(100)
    assert metrics.pcc(t, t) == pytest.approx(1.0)
