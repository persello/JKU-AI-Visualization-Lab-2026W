"""H1 (size): where does the evidence for a small cone fade, and is it gone or only weak?

Techniques, both on the cached per-cone features (`cone_table.py`):

1. Head score readout: the peak class score the detection head gives under each labelled cone
   at P3, P4 and P5. It shows which FPN level answers for which size, and how the score of the
   cones Phase I missed compares with detected cones and with background boxes.
2. Linear probes on the pooled backbone and neck features: can size be read out, and can a
   probe trained on detected cones and background find the missed cones (without seeing their
   images)? If it can as well as the head's own score, the head is not leaving evidence unused.

    uv run phase2/ai-aided/h1_size.py

Writes `results/h1_*.csv` and `figures/h1_levels.{svg,png}`, `figures/h1_recovery.{svg,png}`.
"""

import analysis
import cone_table
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.metrics import roc_auc_score

sa = analysis.size_analysis
LEVEL_COLOURS = {"p3": "#0b5cad", "p4": "#5aa0e6", "p5": "#b8d4f5"}
LEVEL_NAMES = {"p3": "P3 (stride 8)", "p4": "P4 (stride 16)", "p5": "P5 (stride 32)"}
SMALL_PX = analysis.SMALL
PROBE_LAYERS = ["backbone_p3", "backbone_p4", "backbone_p5", "neck_p3", "neck_p4", "neck_p5"]
BIN_LABELS = [
    "<6",
    "6–8",
    "8–11",
    "11–16",
    "16–23",
    "23–32",
    "32–45",
    "45–64",
    "64–91",
    "91–128",
    "≥128",
]


def head_score(feats: dict[str, np.ndarray]) -> np.ndarray:
    """The best class score under each box over all classes and FPN levels."""
    return np.maximum.reduce([feats[f"peak_{level}"].max(axis=1) for level in analysis.LEVELS])


def level_profile(cones: pd.DataFrame, min_cones: int = sa.MIN_CONES) -> pd.DataFrame:
    """Per size bin: median peak score of the labelled class per level and share of best level."""
    rows = []
    for b, group in cones.groupby("bin"):
        if len(group) < min_cones:
            continue
        row = {"bin": b, "n": len(group), "height": group["height_in"].median()}
        for level in analysis.LEVELS:
            row[level] = group[level].median()
            row[f"share_{level}"] = (group["best"] == level).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def pr_curve(
    gt: pd.DataFrame, pred: pd.DataFrame, thresholds: list[float], low: float, high: float
) -> pd.DataFrame:
    """Recall and precision at each confidence threshold for boxes of height low to high px.

    Uses the Phase I matching (`match_conf`, `gt`): a cone counts when a box of its class with
    IoU 0.5 has at least the threshold's confidence.
    """
    g = gt[(gt["height_in"] >= low) & (gt["height_in"] < high)]
    p = pred[(pred["height_in"] >= low) & (pred["height_in"] < high)]
    rows = []
    for t in thresholds:
        kept = p["conf"] >= t
        hit = (g["match_conf"] >= t).sum()
        correct = (kept & (p["gt"] >= 0)).sum()
        rows.append(
            {
                "threshold": t,
                "recall": hit / len(g),
                "precision": correct / kept.sum() if kept.sum() else np.nan,
                "boxes": int(kept.sum()),
            }
        )
    return pd.DataFrame(rows)


def probe_table(boxes: pd.DataFrame, feats: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per layer: size R² of a ridge probe, and how well a cone probe finds the missed cones."""
    cone = (boxes["source"] == "cone").to_numpy()
    small = (boxes["height_in"] < 16).to_numpy()
    detected = cone & small & (boxes["outcome"] == "detected").to_numpy()
    missed = cone & small & (boxes["outcome"] == "missed").to_numpy()
    background = (boxes["source"] == "background").to_numpy() & small
    groups = boxes["image"].to_numpy()
    log_h = np.log2(boxes["height_in"].to_numpy())
    train_idx = np.where(detected | background)[0]
    labels = detected[train_idx].astype(int)
    missed_idx = np.where(missed)[0]
    rows = []
    for layer in PROBE_LAYERS:
        x = feats[layer]
        r2 = analysis.cv_ridge_r2(x[cone], log_h[cone], groups[cone])
        s_train, s_missed = analysis.oof_scores(x, train_idx, labels, missed_idx, groups)
        threshold = np.percentile(s_train[labels == 0], 95)  # lets 5 % of background through
        rows.append(
            {
                "layer": layer,
                "size_r2": r2,
                "auc_detected_vs_background": roc_auc_score(labels, s_train),
                "missed_found_at_5pct_background": float((s_missed > threshold).mean()),
            }
        )
    score = head_score(feats)
    rows.append(
        {
            "layer": "head score",
            "size_r2": np.nan,
            "auc_detected_vs_background": roc_auc_score(
                detected[detected | background], score[detected | background]
            ),
            "missed_found_at_5pct_background": float(
                (score[missed] > np.percentile(score[background], 95)).mean()
            ),
        }
    )
    return pd.DataFrame(rows)


# Direct labels, in the empty space next to each level's curve.
LEVEL_LABEL_AT = {
    "p3": (4.4, 0.9, "left"),
    "p4": (17, 0.45, "left"),
    "p5": (14, 0.045, "left"),
}


def plot_levels(profile: pd.DataFrame, ax_left: Axes, ax_right: Axes) -> None:
    for level in analysis.LEVELS:
        ax_left.plot(
            profile["height"], profile[level], color=LEVEL_COLOURS[level], marker="o", ms=5,
        )  # fmt: skip
        x, y, ha = LEVEL_LABEL_AT[level]
        ax_left.text(x, y, LEVEL_NAMES[level], color=sa.INK_2, fontsize=10.5, ha=ha, va="center")
    ax_left.axhline(sa.THRESHOLD, color=sa.MUTED, lw=1.2, ls=(0, (4, 3)))
    ax_left.text(10, sa.THRESHOLD - 0.065, "detection threshold 0.25", color=sa.MUTED, fontsize=10)
    ax_left.set_ylim(0, 1)
    ax_left.set_ylabel("Median class score under the cone")
    sa.log_height_axis(ax_left)

    shares = [profile[f"share_{level}"] for level in analysis.LEVELS]
    ax_right.stackplot(
        profile["height"], *shares, colors=[LEVEL_COLOURS[v] for v in analysis.LEVELS],
        edgecolor=sa.SURFACE, linewidth=1.5,
    )  # fmt: skip
    ax_right.set_ylim(0, 1)
    ax_right.set_ylabel("Share of cones: strongest level")
    sa.log_height_axis(ax_right)


# Direct labels for the survival curves, placed in empty space beside each curve.
LABEL_AT = {
    "detected": (0.89, 0.72, "right"),
    "missed": (0.30, 0.42, "left"),
    "background": (0.30, 0.05, "left"),
}


def plot_recovery(
    ax_left: Axes,
    ax_right: Axes,
    score: np.ndarray,
    boxes: pd.DataFrame,
    curve: pd.DataFrame,
    n_small: int,
) -> None:
    small = (boxes["height_in"] < SMALL_PX).to_numpy()
    cone = (boxes["source"] == "cone").to_numpy()
    groups = {
        "detected": (cone & small & (boxes["outcome"] == "detected").to_numpy(), sa.MUTED, "-"),
        "missed": (cone & small & (boxes["outcome"] == "missed").to_numpy(), sa.OUTCOME_COLOURS[3], "-"),
        "background": ((boxes["source"] == "background").to_numpy() & small, sa.INK, (0, (3, 2))),
    }  # fmt: skip
    xs = np.linspace(0, 0.9, 181)
    for name, (mask, colour, ls) in groups.items():
        kept = np.array([(score[mask] >= x).mean() for x in xs])
        ax_left.plot(xs, kept, color=colour, lw=2.2, ls=ls)
        x, y, ha = LABEL_AT[name]
        ax_left.text(x, y, f"{name} ({mask.sum():,})", color=colour if name != "detected" else sa.INK_2,
                     fontsize=10.5, ha=ha, va="center")  # fmt: skip
    ax_left.axvline(sa.THRESHOLD, color=sa.MUTED, lw=1.2, ls=(0, (4, 3)))
    ax_left.text(sa.THRESHOLD + 0.015, 0.62, "threshold 0.25", color=sa.MUTED, fontsize=10)
    ax_left.set_xlabel("Highest class score under the box")
    ax_left.set_ylabel("Share of boxes scoring at least this")
    ax_left.set_ylim(0, 1.02)

    ax_right.plot(curve["recall"], curve["precision"], color=sa.OUTCOME_COLOURS[3], lw=2.2)
    for t in (0.5, 0.25, 0.1, 0.05):
        row = curve.iloc[(curve["threshold"] - t).abs().argmin()]
        ax_right.plot(row["recall"], row["precision"], "o", color=sa.INK, ms=6, zorder=3)
        ax_right.annotate(
            f"{t:g}", (row["recall"], row["precision"]), xytext=(9, 2), textcoords="offset points",
            fontsize=10, color=sa.INK_2,
        )  # fmt: skip
    ax_right.set_xlabel(f"Recall of cones under {SMALL_PX:g} px ({n_small:,} cones)")
    ax_right.set_ylabel("Precision of boxes under 11 px")
    ax_right.set_xlim(0.4, 1.0)
    ax_right.set_ylim(0, 1.0)


def main() -> None:
    boxes, feats = cone_table.load()
    gt, pred, _ = cone_table.phase1_tables()
    analysis.RESULTS.mkdir(parents=True, exist_ok=True)

    peaks = analysis.true_class_peaks(boxes, feats)
    cones = boxes[boxes["source"] == "cone"].join(peaks)
    cones["best"] = analysis.best_level(cones[list(analysis.LEVELS)])
    profile = level_profile(cones)
    profile["label"] = [BIN_LABELS[int(b)] for b in profile["bin"]]
    profile.to_csv(analysis.RESULTS / "h1_levels.csv", index=False)

    score = head_score(feats)
    thresholds = [float(t) for t in np.round(np.arange(0.9, 0.0, -0.01), 2)]
    curve = pr_curve(gt, pred, thresholds, 0.0, SMALL_PX)
    curve.to_csv(analysis.RESULTS / "h1_small_pr.csv", index=False)

    small = (boxes["height_in"] < SMALL_PX).to_numpy()
    cone = (boxes["source"] == "cone").to_numpy()
    summary = []
    for name, mask in {
        "detected": cone & small & (boxes["outcome"] == "detected").to_numpy(),
        "missed": cone & small & (boxes["outcome"] == "missed").to_numpy(),
        "background": (boxes["source"] == "background").to_numpy() & small,
    }.items():
        s = score[mask]
        summary.append(
            {
                "group": name,
                "n": int(mask.sum()),
                "median_score": float(np.median(s)),
                "share_above_0.25": float((s >= 0.25).mean()),
                "share_above_0.10": float((s >= 0.10).mean()),
            }
        )
    pd.DataFrame(summary).to_csv(analysis.RESULTS / "h1_score_groups.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))

    probes = probe_table(boxes, feats)
    probes.to_csv(analysis.RESULTS / "h1_probes.csv", index=False)
    print(probes.round(3).to_string(index=False))

    sa.style()
    fig, (a, b) = plt.subplots(1, 2, figsize=sa.FIGSIZE, constrained_layout=True)
    plot_levels(profile, a, b)
    analysis.save_figure(fig, "h1_levels")
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=sa.FIGSIZE, constrained_layout=True)
    n_small = int((gt["height_in"] < SMALL_PX).sum())
    plot_recovery(a, b, score, boxes, curve, n_small)
    analysis.save_figure(fig, "h1_recovery")
    plt.close(fig)
    print(profile.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
