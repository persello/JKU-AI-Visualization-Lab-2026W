"""Helpers shared by the Phase II analysis scripts (H1 size, H2 camera, H3 blur).

Statistics (cross-validated probes, neighbour shares, bootstrap intervals), the groups of
Phase I, and figure output that reuses the Phase I look (`size_analysis.style()` and its
colours), so Phase I and Phase II figures sit side by side on the slides.
"""

from pathlib import Path

import cone_table
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

size_analysis = cone_table.size_analysis
FIGURES = Path("phase2/ai-aided/figures")
RESULTS = Path("phase2/ai-aided/results")
LEVELS = ("p3", "p4", "p5")
SMALL, LARGE = 11.0, 32.0  # Phase I size groups: under 11 px, 11 to 32 px, 32 px and up


def size_group(height_in: pd.Series) -> pd.Series:
    """'small' (< 11 px at the model input), 'medium' (11 to 32 px) or 'large' (32 px and up)."""
    return pd.Series(
        np.select([height_in < SMALL, height_in < LARGE], ["small", "medium"], "large"),
        index=height_in.index,
    )


def true_class_peaks(boxes: pd.DataFrame, feats: dict[str, np.ndarray]) -> pd.DataFrame:
    """Peak class score under each box per FPN level: of the labelled class for cones, else the best."""
    out = {}
    is_cone = (boxes["source"] == "cone").to_numpy()
    cls = boxes["cls"].to_numpy().clip(min=0)
    rows = np.arange(len(boxes))
    for level in LEVELS:
        peak = feats[f"peak_{level}"]
        out[level] = np.where(is_cone, peak[rows, cls], peak.max(axis=1))
    return pd.DataFrame(out, index=boxes.index)


def best_level(peaks: pd.DataFrame) -> pd.Series:
    """The FPN level with the highest peak score for each box."""
    return peaks[list(LEVELS)].idxmax(axis=1)


def cv_ridge_r2(x: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 10.0) -> float:
    """Cross-validated R² of a ridge probe; folds never split an image."""
    pred = np.zeros(len(y), dtype=float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    for train, test in GroupKFold(5).split(x, y, groups):
        pred[test] = model.fit(x[train], y[train]).predict(x[test])
    return float(r2_score(y, pred))


def cv_probe_accuracy(x: np.ndarray, y: np.ndarray, groups: np.ndarray, c: float = 0.1) -> float:
    """Cross-validated balanced accuracy of a linear probe; folds never split an image."""
    pred = np.empty(len(y), dtype=y.dtype)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=300))
    for train, test in GroupKFold(5).split(x, y, groups):
        pred[test] = model.fit(x[train], y[train]).predict(x[test])
    return float(balanced_accuracy_score(y, pred))


def oof_scores(
    x: np.ndarray,
    train_idx: np.ndarray,
    labels: np.ndarray,
    score_idx: np.ndarray,
    groups: np.ndarray,
    c: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold linear-probe scores for the training rows and for extra rows.

    A probe is trained on `x[train_idx]` with `labels`, in 5 folds that never split an image.
    Returns the decision score of every training row (from the fold that did not train on it)
    and of every row in `score_idx` (from the folds that did not train on its image), so a
    probe trained on one group of boxes can score another without seeing its images.
    """
    s_train = np.zeros(len(train_idx))
    s_other = np.zeros(len(score_idx))
    train_groups = groups[train_idx]
    for train, test in GroupKFold(5).split(train_idx, labels, train_groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=300))
        model.fit(x[train_idx[train]], labels[train])
        s_train[test] = model.decision_function(x[train_idx[test]])
        held_out = np.isin(groups[score_idx], np.unique(train_groups[test]))
        if held_out.any():
            s_other[held_out] = model.decision_function(x[score_idx[held_out]])
    return s_train, s_other


def neighbour_share(
    ref: np.ndarray,
    ref_is_target: np.ndarray,
    query: np.ndarray,
    k: int = 15,
    ref_groups: np.ndarray | None = None,
    query_groups: np.ndarray | None = None,
) -> np.ndarray:
    """Share of the k nearest reference boxes that are `target` (e.g. background), per query.

    With groups, reference boxes of the query's own image are skipped.
    """
    extra = 0 if ref_groups is None else 200
    nn = NearestNeighbors(n_neighbors=min(k + extra, len(ref))).fit(ref)
    _, idx = nn.kneighbors(query)
    shares = np.empty(len(query))
    for i, row in enumerate(idx):
        if ref_groups is not None and query_groups is not None:
            row = row[ref_groups[row] != query_groups[i]]
        row = row[:k]
        shares[i] = ref_is_target[row].mean() if len(row) else np.nan
    return shares


def bootstrap_ci(values: np.ndarray, seed: int = 0, draws: int = 1000) -> tuple[float, float]:
    """95 % bootstrap interval of the mean."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (draws, len(values))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def save_figure(fig: Figure, name: str, directory: Path = FIGURES) -> None:
    """Write `name`.svg (for Typst) and `name`.png (for a quick look)."""
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.svg")
    fig.savefig(directory / f"{name}.png", dpi=200)
