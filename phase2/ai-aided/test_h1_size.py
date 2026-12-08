"""Tests for the helpers of h1_size.py (synthetic data)."""

import h1_size
import numpy as np
import pandas as pd
import pytest


def test_pr_curve_counts_matched_boxes_above_each_threshold() -> None:
    gt = pd.DataFrame({"height_in": [5.0, 6.0, 7.0, 40.0], "match_conf": [0.9, 0.2, np.nan, 0.9]})
    pred = pd.DataFrame(
        {
            "height_in": [5.0, 6.0, 6.0, 40.0],
            "conf": [0.9, 0.2, 0.15, 0.9],
            "gt": [0, 1, -1, 3],
        }
    )
    curve = h1_size.pr_curve(gt, pred, [0.5, 0.1], low=0.0, high=11.0)
    # Three small cones. At 0.5 one is found with one box (precision 1); at 0.1 two cones, 3 boxes.
    assert curve["recall"].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert curve["precision"].tolist() == pytest.approx([1.0, 2 / 3])


def test_pr_curve_gives_nan_precision_when_nothing_is_kept() -> None:
    gt = pd.DataFrame({"height_in": [5.0], "match_conf": [0.3]})
    pred = pd.DataFrame({"height_in": [5.0], "conf": [0.3], "gt": [0]})
    curve = h1_size.pr_curve(gt, pred, [0.9], low=0.0, high=11.0)
    assert curve["recall"].tolist() == [0.0]
    assert np.isnan(curve["precision"].iloc[0])


def test_head_score_is_the_best_class_over_all_levels() -> None:
    feats = {
        "peak_p3": np.array([[0.1, 0.2, 0, 0, 0]]),
        "peak_p4": np.array([[0, 0, 0.7, 0, 0]]),
        "peak_p5": np.array([[0, 0, 0, 0.3, 0]]),
    }
    assert h1_size.head_score(feats).tolist() == pytest.approx([0.7])


def test_level_profile_has_one_row_per_populated_bin() -> None:
    cones = pd.DataFrame(
        {
            "bin": [0, 0, 1, 1, 1],
            "height_in": [5.0, 5.2, 7.0, 7.1, 6.9],
            "p3": [0.6, 0.7, 0.9, 0.8, 0.85],
            "p4": [0.1, 0.1, 0.2, 0.1, 0.1],
            "p5": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    cones["best"] = ["p3"] * 5
    profile = h1_size.level_profile(cones, min_cones=3)
    assert profile["bin"].tolist() == [1]
    assert profile["p3"].iloc[0] == pytest.approx(0.85)
    assert profile["share_p3"].iloc[0] == pytest.approx(1.0)
