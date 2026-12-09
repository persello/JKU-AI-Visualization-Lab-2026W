"""Tests for gradcam.py. The model tests need the trained weights and the test split."""

from pathlib import Path

import features
import gradcam
import numpy as np
import pandas as pd
import pytest

WEIGHTS = Path("runs/yolo26s-1280/weights/best.pt")
TEST_IMAGES = Path("data/fsoco5/test/images")
needs_model = pytest.mark.skipif(
    not WEIGHTS.exists() or not TEST_IMAGES.exists(),
    reason="needs the trained weights and data/fsoco5 (see README)",
)


def test_mass_shares_split_the_map_into_box_ring_and_rest() -> None:
    cam = np.zeros((40, 40))
    cam[10:20, 10:20] = 1.0  # inside the box
    cam[32:37, 32:37] = 1.0  # far away
    box = np.array([10.0, 10.0, 20.0, 20.0])
    inside, ring = gradcam.mass_shares(cam, box, ring=10)
    assert inside == pytest.approx(100 / 125)
    assert ring == pytest.approx(0.0)  # the far block is outside the ring too


def test_mass_shares_put_the_ring_mass_around_the_box() -> None:
    cam = np.zeros((40, 40))
    cam[10:20, 10:20] = 1.0
    cam[5:10, 10:20] = 1.0  # just above the box
    inside, ring = gradcam.mass_shares(cam, np.array([10.0, 10.0, 20.0, 20.0]), ring=10)
    assert inside == pytest.approx(2 / 3)
    assert ring == pytest.approx(1 / 3)


def test_mass_shares_of_an_empty_map_are_nan() -> None:
    inside, ring = gradcam.mass_shares(np.zeros((8, 8)), np.array([1.0, 1.0, 3.0, 3.0]), ring=2)
    assert np.isnan(inside) and np.isnan(ring)


def test_rank_correlation_is_one_for_monotone_maps_and_negative_for_reversed() -> None:
    a = np.arange(16.0).reshape(4, 4)
    assert gradcam.rank_correlation(a, a**2) == pytest.approx(1.0)
    assert gradcam.rank_correlation(a, -a) == pytest.approx(-1.0)


def test_sample_cones_takes_up_to_n_per_group() -> None:
    boxes = pd.DataFrame(
        {
            "box_id": range(8),
            "image": ["a"] * 8,
            "team": ["amz"] * 8,
            "source": ["cone"] * 8,
            "outcome": ["detected"] * 5 + ["missed"] * 3,
            "height_in": [8, 9, 10, 20, 21, 8, 9, 10],
            "cls": [0] * 8,
        }
    )
    picked = gradcam.sample_cones(boxes, per_group=2, seed=0)
    counts = picked.groupby(["outcome", "size"]).size()
    assert counts.max() <= 2
    assert set(picked["outcome"]) == {"detected", "missed"}


@needs_model
def test_gradcam_returns_a_non_negative_map_at_the_layer_resolution() -> None:
    model = features.load_model(WEIGHTS, device="cpu")
    boxes = pd.DataFrame({"x0": [481.9], "y0": [949.7], "x1": [558.0], "y1": [1038.8]})
    cams, lb = gradcam.cams(model, TEST_IMAGES / "amz_amz_00000.jpg", boxes, np.array([2]))
    assert cams[0].shape == (lb.tensor.shape[2] // 8, lb.tensor.shape[3] // 8)
    assert (cams[0] >= 0).all()
    assert cams[0].max() > 0
