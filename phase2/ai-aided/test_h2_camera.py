"""Tests for the helpers of h2_camera.py (synthetic data)."""

import h2_camera
import numpy as np
import pandas as pd
import pytest


def test_centroid_distances_are_symmetric_with_a_zero_diagonal() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 8))
    labels = np.array(["a"] * 100 + ["b"] * 100 + ["c"] * 100)
    x[labels == "b"] += 3.0
    names, dist = h2_camera.centroid_distances(x, labels)
    assert names == ["a", "b", "c"]
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0)
    assert dist[0, 1] > dist[0, 2]  # b is shifted away from a, c is not


def test_centroid_distances_follow_the_requested_group_order() -> None:
    x = np.eye(4)
    names, _ = h2_camera.centroid_distances(x, np.array(["z", "z", "a", "a"]), order=["z", "a"])
    assert names == ["z", "a"]


def test_neighbour_composition_counts_each_reference_kind() -> None:
    ref = np.array([[0.0, 0], [0.1, 0], [0.2, 0], [9, 9]])
    kinds = np.array(["detected", "background", "false", "detected"])
    query = np.array([[0.05, 0.0]])
    comp = h2_camera.neighbour_composition(ref, kinds, query, k=3)
    assert comp.loc[0, "detected"] == pytest.approx(1 / 3)
    assert comp.loc[0, "background"] == pytest.approx(1 / 3)
    assert comp.loc[0, "false"] == pytest.approx(1 / 3)


def test_team_probe_sample_is_balanced_and_in_the_size_range() -> None:
    boxes = pd.DataFrame(
        {
            "source": ["cone"] * 12,
            "team": ["a"] * 6 + ["b"] * 4 + ["c"] * 2,
            "height_in": [9.0, 9.5, 10.0, 12.0, 14.0, 40.0, 9.0, 9.5, 10.0, 11.0, 9.0, 9.2],
        }
    )
    idx = h2_camera.balanced_team_sample(boxes, low=8, high=16, seed=0)
    teams = boxes.loc[idx, "team"].value_counts()
    assert teams.nunique() == 1  # equal count per team
    assert teams.iloc[0] == 2
    assert boxes.loc[idx, "height_in"].between(8, 16).all()


def test_shift_summary_separates_camera_and_size_distances() -> None:
    names = ["a small", "a medium", "b small", "b medium"]
    dist = np.array(
        [
            [0.0, 1.0, 0.1, 1.2],
            [1.0, 0.0, 1.1, 0.2],
            [0.1, 1.1, 0.0, 1.0],
            [1.2, 0.2, 1.0, 0.0],
        ]
    )
    shifts = h2_camera.shift_summary(names, dist).set_index(["cause", "case"])["distance"]
    assert shifts[("camera", "small")] == pytest.approx(0.1)
    assert shifts[("camera", "medium")] == pytest.approx(0.2)
    assert shifts[("size", "S–M")] == pytest.approx(1.0)  # mean of the two within-team pairs
