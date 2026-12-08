"""Tests for cone_table.py. The table test needs the Phase I outputs (not in git)."""

from pathlib import Path

import cone_table
import numpy as np
import pandas as pd
import pytest

needs_phase1 = pytest.mark.skipif(
    not Path("runs/phase1/test/predictions.csv").exists()
    or not Path("data/fsoco5/test/labels").exists(),
    reason="needs runs/phase1/test and data/fsoco5 (see README)",
)


def test_select_false_keeps_confident_boxes_that_are_not_correct() -> None:
    pred = pd.DataFrame(
        {
            "conf": [0.9, 0.9, 0.9, 0.9, 0.9, 0.1],
            "kind": ["correct", "duplicate", "background", "box off", "wrong class", "background"],
        }
    )
    false = cone_table.select_false(pred)
    assert list(false["kind"]) == ["background", "box off", "wrong class"]


@needs_phase1
def test_phase1_boxes_has_every_labelled_cone_and_the_phase1_outcomes() -> None:
    boxes = cone_table.phase1_boxes()
    cones = boxes[boxes["source"] == "cone"]
    assert len(cones) == 19089
    assert set(cones["outcome"]) == {"detected", "box off", "wrong class", "missed"}
    assert boxes["box_id"].is_unique
    # Phase I: recall (detected / all labelled) is 0.936 on the test split.
    assert (cones["outcome"] == "detected").mean() == pytest.approx(0.936, abs=0.002)
    assert set(boxes["team"]) == {"amz", "aristurtle", "eufs", "penn"}


def test_sample_background_boxes_overlap_no_cone_and_no_detection() -> None:
    images = pd.DataFrame({"image": ["a"], "width": [1000], "height": [800]})
    images["team"] = "a"
    images["scale"] = 1.0
    gt = pd.DataFrame(
        {"image": ["a"], "cls": [0], "x0": [400.0], "y0": [300.0], "x1": [440.0], "y1": [380.0]}
    )
    pred = pd.DataFrame(
        {
            "image": ["a"],
            "cls": [0],
            "conf": [0.9],
            "x0": [600.0],
            "y0": [100.0],
            "x1": [640.0],
            "y1": [180.0],
        }
    )
    bg = cone_table.sample_background(gt, pred, images, per_image=20)
    assert len(bg) > 0
    assert (bg["source"] == "background").all()
    boxes = bg[["x0", "y0", "x1", "y1"]].to_numpy()
    others = np.array([[400, 300, 440, 380], [600, 100, 640, 180]], dtype=float)
    assert cone_table.size_analysis.iou_matrix(boxes, others).max() == 0
    assert (boxes[:, 0] >= 0).all() and (boxes[:, 2] <= 1000).all()
    assert (boxes[:, 1] >= 0).all() and (boxes[:, 3] <= 800).all()
