"""Tests for cone_pass.py. The pass tests need the trained weights and the test split."""

from pathlib import Path

import cone_pass
import features
import numpy as np
import pandas as pd
import pytest
import torch

WEIGHTS = Path("runs/yolo26s-1280/weights/best.pt")
TEST_IMAGES = Path("data/fsoco5/test/images")
needs_model = pytest.mark.skipif(
    not WEIGHTS.exists() or not TEST_IMAGES.exists(),
    reason="needs the trained weights and data/fsoco5 (see README)",
)


def _logits(h: int, w: int) -> torch.Tensor:
    return torch.full((1, 5, h, w), -10.0)


def test_peak_scores_takes_the_highest_cell_whose_centre_is_inside_the_box() -> None:
    cls = _logits(4, 4)
    cls[0, 1, 1, 2] = 2.0  # cell (row 1, col 2): centre (20, 12) at stride 8
    cls[0, 0, 3, 3] = 5.0  # outside the box
    box = torch.tensor([[16.0, 8.0, 24.0, 16.0]])
    peak = cone_pass.peak_scores(cls, box, stride=8)
    assert peak.shape == (1, 5)
    assert peak[0, 1] == pytest.approx(torch.sigmoid(torch.tensor(2.0)).item())
    assert peak[0, 0] < 0.01


def test_peak_scores_falls_back_to_the_cell_under_the_box_centre() -> None:
    cls = _logits(4, 4)
    cls[0, 2, 0, 0] = 1.0  # cell (0, 0) has its centre at (4, 4)
    box = torch.tensor([[1.0, 1.0, 3.0, 3.0]])  # contains no cell centre
    peak = cone_pass.peak_scores(cls, box, stride=8)
    assert peak[0, 2] == pytest.approx(torch.sigmoid(torch.tensor(1.0)).item())


def test_peak_scores_clips_boxes_that_leave_the_map() -> None:
    cls = _logits(2, 2)
    box = torch.tensor([[-50.0, -50.0, 100.0, 100.0], [30.0, 30.0, 40.0, 40.0]])
    peak = cone_pass.peak_scores(cls, box, stride=8)
    assert peak.shape == (2, 5)
    assert torch.isfinite(peak).all()


def test_blur_line_is_normalised_and_has_the_requested_length() -> None:
    kernel = cone_pass.motion_kernel(8, "horizontal")
    assert kernel.shape == (1, 8)
    assert kernel.sum() == pytest.approx(1.0)
    assert cone_pass.motion_kernel(8, "vertical").shape == (8, 1)


def test_blur_leaves_the_image_alone_for_length_one() -> None:
    image = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    assert np.array_equal(cone_pass.blur(image, 1, "horizontal"), image)


def test_blur_smears_a_dot_along_the_direction() -> None:
    image = np.zeros((21, 21, 3), dtype=np.uint8)
    image[10, 10] = 255
    out = cone_pass.blur(image, 5, "horizontal")
    assert out[10, 8:13].min() > 0
    assert out[8, 10].max() == 0


def test_cka_is_one_for_identical_and_rotated_features() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 16))
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    assert cone_pass.linear_cka(x, x) == pytest.approx(1.0)
    assert cone_pass.linear_cka(x, x @ q * 3.0) == pytest.approx(1.0)


def test_cka_is_low_for_independent_features() -> None:
    rng = np.random.default_rng(1)
    assert cone_pass.linear_cka(rng.normal(size=(500, 8)), rng.normal(size=(500, 8))) < 0.15


@needs_model
def test_pool_image_returns_one_row_per_box_for_every_layer() -> None:
    model = features.load_model(WEIGHTS, device="cpu")
    boxes = pd.DataFrame(
        {"x0": [481.9, 100.0], "y0": [949.7, 900.0], "x1": [558.0, 140.0], "y1": [1038.8, 960.0]}
    )
    pooled = cone_pass.pool_image(model, TEST_IMAGES / "amz_amz_00000.jpg", boxes)
    assert set(cone_pass.POOLED) <= set(pooled)
    for name in cone_pass.POOLED:
        assert pooled[name].shape[0] == 2
    assert pooled["peak_p3"].shape == (2, 5)
    assert np.isfinite(pooled["neck_p3"]).all()
