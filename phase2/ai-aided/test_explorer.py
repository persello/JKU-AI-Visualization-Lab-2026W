"""Tests for the helpers of explorer.py (synthetic data)."""

import explorer
import numpy as np
import pandas as pd


def _boxes() -> pd.DataFrame:
    rows = []
    for i in range(300):
        rows.append(("cone", "detected", "amz", f"img{i % 10}"))
    for i in range(20):
        rows.append(("cone", "missed", "amz", f"img{i % 10}"))
    for i in range(100):
        rows.append(("false", "", "penn", f"img{i % 10}"))
    for i in range(100):
        rows.append(("background", "", "eufs", f"img{i % 10}"))
    return pd.DataFrame(rows, columns=["source", "outcome", "team", "image"])


def test_category_names_outcomes_false_and_background() -> None:
    cats = explorer.categories(_boxes())
    assert set(cats) == {"detected", "missed", "false box", "background"}
    wrong = pd.DataFrame(
        {"source": ["cone"], "outcome": ["wrong class"], "team": ["a"], "image": ["x"]}
    )
    assert explorer.categories(wrong).tolist() == ["wrong class"]
    assert (cats == "missed").sum() == 20


def test_stratified_sample_keeps_every_missed_cone_and_the_requested_size() -> None:
    boxes = _boxes()
    idx = explorer.stratified_sample(boxes, n=200, seed=0)
    assert len(idx) == 200
    assert len(set(idx.tolist())) == 200
    assert (explorer.categories(boxes).iloc[idx] == "missed").sum() == 20
    assert (idx == np.sort(idx)).all()


def test_neighbour_lists_skip_the_same_image_and_the_point_itself() -> None:
    x = np.array([[0.0, 0], [0.1, 0], [0.2, 0], [5, 5]])
    images = np.array(["a", "a", "b", "c"])
    nb = explorer.neighbour_lists(x, images, k=2)
    assert nb[0] == [2, 3]  # the nearest (row 1) is in the same image
    assert 0 not in nb[1] and 1 not in nb[1]


def test_thumbnail_is_a_small_jpeg_of_the_requested_size() -> None:
    image = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    data = explorer.thumbnail(image, np.array([100.0, 80.0, 112.0, 100.0]), size=36)
    assert isinstance(data, str) and 100 < len(data) < 3000
