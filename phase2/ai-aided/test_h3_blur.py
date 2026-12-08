"""Tests for the helpers of h3_blur.py (synthetic data)."""

import h3_blur
import numpy as np
import pandas as pd
import pytest


def test_row_cosine_is_one_for_equal_rows_and_zero_for_orthogonal() -> None:
    a = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    b = np.array([[3.0, 0.0], [1.0, 0.0], [2.0, 2.0]])
    assert h3_blur.row_cosine(a, b).tolist() == pytest.approx([1.0, 0.0, 1.0])


def test_sample_images_takes_the_same_number_from_every_team() -> None:
    images = pd.DataFrame(
        {
            "image": [f"{t}_{i}" for t in "abc" for i in range(10)],
            "team": [t for t in "abc" for _ in range(10)],
        }
    )
    picked = h3_blur.sample_images(images, per_team=4, seed=0)
    assert len(picked) == 12
    assert pd.Series([p.split("_")[0] for p in picked]).value_counts().tolist() == [4, 4, 4]
    assert picked == h3_blur.sample_images(images, per_team=4, seed=0)


def test_unmatched_detections_keeps_boxes_with_no_label_nearby() -> None:
    dets = pd.DataFrame(
        {"x0": [0.0, 100.0], "y0": [0.0, 100.0], "x1": [10.0, 110.0], "y1": [20.0, 120.0]}
    )
    gt = pd.DataFrame({"x0": [1.0], "y0": [1.0], "x1": [10.0], "y1": [20.0]})
    out = h3_blur.unmatched_detections(dets, gt)
    assert out[["x0", "y0"]].to_numpy().tolist() == [[100.0, 100.0]]


def test_condition_label_names_direction_and_length() -> None:
    assert h3_blur.condition_label("horizontal", 8) == "horizontal 8 px"
    assert h3_blur.condition_label("none", 0) == "sharp"
