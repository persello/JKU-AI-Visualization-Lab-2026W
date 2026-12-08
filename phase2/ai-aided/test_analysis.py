"""Tests for analysis.py (synthetic data only)."""

import analysis
import numpy as np
import pandas as pd
import pytest


def test_true_class_peaks_reads_the_column_of_the_labelled_class() -> None:
    boxes = pd.DataFrame({"source": ["cone", "cone", "false"], "cls": [0, 2, 1]})
    peak = np.zeros((3, 5))
    peak[0, 0], peak[0, 1] = 0.7, 0.9
    peak[1, 2] = 0.4
    peak[2, 1] = 0.6
    feats = {"peak_p3": peak, "peak_p4": peak * 0.5, "peak_p5": peak * 0.1}
    out = analysis.true_class_peaks(boxes, feats)
    # Cones: the labelled class. Other boxes: the best class.
    assert out["p3"].tolist() == pytest.approx([0.7, 0.4, 0.6])
    assert out["p4"].tolist() == pytest.approx([0.35, 0.2, 0.3])


def test_best_level_names_the_level_with_the_highest_peak() -> None:
    peaks = pd.DataFrame({"p3": [0.1, 0.8], "p4": [0.5, 0.2], "p5": [0.2, 0.1]})
    assert analysis.best_level(peaks).tolist() == ["p4", "p3"]


def test_cv_r2_finds_a_linear_signal_and_not_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 10))
    y = x[:, 0] * 2 + rng.normal(scale=0.1, size=400)
    groups = np.repeat(np.arange(40), 10)
    assert analysis.cv_ridge_r2(x, y, groups) > 0.9
    assert analysis.cv_ridge_r2(x, rng.normal(size=400), groups) < 0.1


def test_cv_accuracy_is_balanced_and_beats_chance_only_with_signal() -> None:
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 100)
    x = rng.normal(size=(300, 6))
    groups = rng.integers(0, 30, 300)
    assert analysis.cv_probe_accuracy(x, y, groups) < 0.45
    x[:, 0] += y * 3
    assert analysis.cv_probe_accuracy(x, y, groups) > 0.8  # chance is 0.33


def test_neighbour_share_counts_the_reference_label_among_the_nearest() -> None:
    ref = np.array([[0.0, 0], [0.1, 0], [10, 10], [10.1, 10]])
    is_bg = np.array([True, True, False, False])
    query = np.array([[0.05, 0.0], [10.05, 10.0]])
    share = analysis.neighbour_share(ref, is_bg, query, k=2)
    assert share.tolist() == pytest.approx([1.0, 0.0])


def test_neighbour_share_skips_reference_boxes_of_the_same_image() -> None:
    ref = np.array([[0.0, 0], [0.1, 0], [5, 5], [5.1, 5]])
    is_bg = np.array([True, True, False, False])
    ref_groups = np.array(["a", "a", "b", "b"])
    query = np.array([[0.05, 0.0]])
    # The two nearest belong to image "a", the query's own image: they must not count.
    share = analysis.neighbour_share(ref, is_bg, query, k=2, ref_groups=ref_groups,
                                     query_groups=np.array(["a"]))  # fmt: skip
    assert share.tolist() == pytest.approx([0.0])


def test_size_group_uses_the_phase1_cuts() -> None:
    heights = pd.Series([5.0, 10.9, 11.0, 31.9, 32.0, 80.0])
    assert analysis.size_group(heights).tolist() == [
        "small", "small", "medium", "medium", "large", "large",
    ]  # fmt: skip


def test_bootstrap_ci_brackets_the_mean() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(5.0, 1.0, 300)
    lo, hi = analysis.bootstrap_ci(values, seed=0)
    assert lo < values.mean() < hi
    assert hi - lo < 0.6


def test_oof_scores_score_unseen_rows_without_training_on_their_image() -> None:
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(size=(n, 5))
    labels_all = rng.integers(0, 2, n)
    x[:, 0] += labels_all * 4
    groups = rng.integers(0, 40, n).astype(str)
    train_idx = np.arange(0, 300)
    score_idx = np.arange(300, 400)
    s_train, s_other = analysis.oof_scores(x, train_idx, labels_all[train_idx], score_idx, groups)
    assert s_train.shape == (300,) and s_other.shape == (100,)
    # The signal is in column 0, so the held-out rows are scored in the right order.
    assert np.corrcoef(s_other, labels_all[score_idx])[0, 1] > 0.7
