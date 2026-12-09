"""Draw the Phase II figures from the tables of analyse_features.py and saliency.py.

Figures follow the Phase I style (phase1/human-only/size_analysis.py): slide-sized, PNG and SVG.
"""

import matplotlib

matplotlib.use("Agg")

import common as c
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import sa
from matplotlib.patches import Rectangle

FIGURES = c.OUT / "figures"
RESULTS = c.OUT / "results"
FOUND_NAMES = {True: "found", False: "not found"}


def outcome_colour(found: bool) -> str:
    return c.DETECTED if found else c.MISSED


def plot_colour_probe(probes: pd.DataFrame) -> None:
    p = probes[probes["found"] == "colour"]
    order = list(c.LAYERS.values())
    fig, ax = plt.subplots(figsize=sa.FIGSIZE)
    for (g, colour), marker in zip(zip(c.GROUP_NAMES, c.GROUP_COLOURS), ["o", "s", "D"]):
        r = p[p["group"] == g].set_index("name").loc[order]
        ax.plot(
            range(len(order)),
            r["auc"],
            color=colour,
            marker=marker,
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=g,
        )
    ax.axvspan(4.5, 7.5, color=sa.GRID, alpha=0.5, linewidth=0)
    ax.text(6, 0.705, "neck: what the head reads", ha="center", color=sa.INK_2)
    ax.set_xticks(
        range(len(order)),
        [n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in order],
        fontsize=10,
    )
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("Blue vs yellow: probe accuracy")
    ax.legend(loc="lower left")
    fig.tight_layout()
    sa.save(fig, FIGURES, "colour_probe_by_layer")


def plot_coneness(cones: pd.DataFrame, bg_score: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=sa.FIGSIZE, sharey=True, sharex=True)
    bins = np.linspace(-20, 20, 41)
    for ax, g in zip(axes, c.GROUP_NAMES):
        ax.hist(
            bg_score,
            bins=bins,
            density=True,
            histtype="stepfilled",
            color=c.BACKGROUND,
            alpha=0.25,
            label="background points",
        )
        for fnd in (True, False):
            s = cones.loc[(cones["group"] == g) & (cones["found"] == fnd), "coneness_16"]
            ax.hist(
                s,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=outcome_colour(fnd),
                label=f"{FOUND_NAMES[fnd]} ({len(s):,})",
            )
        ax.set_title(g, loc="left")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_yticks([])
    axes[1].set_xlabel("P3 cone probe output (log-odds): left is background, right is cone")
    fig.tight_layout()
    sa.save(fig, FIGURES, "cone_probe_found_missed")


def plot_neighbours(knn: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=sa.FIGSIZE)
    for fnd in (True, False):
        r = knn[(knn["layer"] == 16) & (knn["found"] == fnd) & (knn["n"] >= 10)]
        ax.plot(
            r["height"],
            r["bg_share"],
            color=outcome_colour(fnd),
            marker="o",
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=FOUND_NAMES[fnd],
        )
        for x, y, n in zip(r["height"], r["bg_share"], r["n"]):
            if not fnd:
                ax.text(x, y + 0.02, f"{n}", ha="center", color=sa.MUTED, fontsize=10)
    sa.log_height_axis(ax)
    ax.set_ylabel(f"Share of the {10} nearest neighbours\nthat are background points")
    ax.set_ylim(0, 0.6)
    ax.text(4.3, 0.55, "neck P3 features; numbers: cones not found", color=sa.INK_2)
    ax.legend(loc="center left")
    fig.tight_layout()
    sa.save(fig, FIGURES, "neighbours_background_share")


def plot_pca(cones: pd.DataFrame, bg: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=sa.FIGSIZE, sharex=True, sharey=True)
    b = bg.sample(4000, random_state=0)
    for ax, g in zip(axes, c.GROUP_NAMES):
        ax.scatter(
            b["pc1"],
            b["pc2"],
            s=3,
            color=c.BACKGROUND,
            alpha=0.15,
            linewidths=0,
            label="background",
        )
        r = cones[cones["group"] == g]
        f = r[r["found"]]
        f = f.iloc[rng.permutation(len(f))[:2000]]
        m = r[~r["found"]]
        ax.scatter(
            f["pc1"], f["pc2"], s=3, color=c.DETECTED, alpha=0.3, linewidths=0, label="found"
        )
        ax.scatter(
            m["pc1"], m["pc2"], s=6, color=c.MISSED, alpha=0.7, linewidths=0, label="not found"
        )
        ax.set_title(g, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="lower left", markerscale=3, fontsize=10)
    fig.supxlabel("First two principal components of the P3 features at the cone's centre")
    fig.tight_layout()
    sa.save(fig, FIGURES, "pca_p3")


def plot_blur(blur: pd.DataFrame, cones: pd.DataFrame) -> None:
    height = cones.set_index("cone")["height_in"]
    blur = blur.assign(rel=blur["length"] / height.loc[blur["cone"]].to_numpy())
    fig, axes = plt.subplots(1, 2, figsize=sa.FIGSIZE)
    for (g, colour), marker in zip(zip(c.GROUP_NAMES, c.GROUP_COLOURS), ["o", "s", "D"]):
        r = blur[blur["group"] == g]
        a = r.groupby("length")["score"].apply(lambda s: (s >= sa.THRESHOLD).mean())
        axes[0].plot(
            a.index,
            a.values,
            color=colour,
            marker=marker,
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=g,
        )
        edges = 2.0 ** np.arange(-3, 3.5, 0.5)
        rr = r[r["length"] > 0]
        k = np.digitize(rr["rel"], edges)
        q = rr.groupby(k).agg(
            rel=("rel", "median"),
            n=("score", "size"),
            found=("score", lambda s: (s >= sa.THRESHOLD).mean()),
        )
        q = q[q["n"] >= 30]
        axes[1].plot(
            q["rel"],
            q["found"],
            color=colour,
            marker=marker,
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=g,
        )
    axes[0].set_xticks([0, 4, 8, 16, 32])
    axes[0].set_xlabel("Motion blur length (px at the model input)")
    axes[0].set_ylabel("Share of cones still found")
    axes[0].legend(loc="lower left")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([0.25, 0.5, 1, 2, 4, 8], ["¼", "½", "1", "2", "4", "8"])
    axes[1].axvline(1, color=sa.AXIS, linewidth=1)
    axes[1].set_xlabel("Blur length ÷ cone height")
    for ax in axes:
        ax.set_ylim(0, 1.02)
    fig.tight_layout()
    sa.save(fig, FIGURES, "blur_relative_to_size")


def plot_blur_features(blur: pd.DataFrame) -> None:
    """How far the P3 features move under blur, and where the cone probe puts them."""
    fig, axes = plt.subplots(1, 2, figsize=sa.FIGSIZE)
    for (g, colour), marker in zip(zip(c.GROUP_NAMES, c.GROUP_COLOURS), ["o", "s", "D"]):
        r = blur[blur["group"] == g].groupby("length")
        axes[0].plot(
            r["cos_16"].median(),
            color=colour,
            marker=marker,
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=g,
        )
        axes[1].plot(
            r["coneness_16"].median(),
            color=colour,
            marker=marker,
            markersize=7,
            markeredgecolor=sa.SURFACE,
            label=g,
        )
    axes[0].set_ylabel("Cosine similarity to the sharp\nP3 feature (median)")
    axes[1].set_ylabel("P3 cone probe output (median)")
    axes[1].axhline(0, color=sa.AXIS, linewidth=1)
    axes[1].text(0, 0.4, "↑ cone", color=sa.INK_2)
    axes[1].text(0, -0.4, "↓ background", va="top", color=sa.INK_2)
    for ax in axes:
        ax.set_xticks([0, 4, 8, 16, 32])
        ax.set_xlabel("Motion blur length (px at the model input)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    sa.save(fig, FIGURES, "blur_features")


def plot_saliency_maps(sal: pd.DataFrame, maps: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(sa.FIGSIZE[0] * 0.75, sa.FIGSIZE[1]))
    vmax = None
    means = {}
    for g in c.GROUP_NAMES:
        for fnd in (True, False):
            keep = ((sal["group"] == g) & (sal["found"] == fnd)).to_numpy()
            means[g, fnd] = maps[keep].mean(axis=0)
    vmax = max(m.max() for m in means.values())
    aspect = float(np.median(sal["aspect"])) if "aspect" in sal else 0.7
    for row, fnd in enumerate((True, False)):
        for col, g in enumerate(c.GROUP_NAMES):
            ax = axes[row, col]
            ax.imshow(means[g, fnd], cmap="magma", vmin=0, vmax=vmax)
            n = int(((sal["group"] == g) & (sal["found"] == fnd)).sum())
            side = maps.shape[1]
            h = side / 6
            ax.add_patch(
                Rectangle(
                    (side / 2 - h * aspect / 2 - 0.5, side / 2 - h / 2 - 0.5),
                    h * aspect,
                    h,
                    fill=False,
                    edgecolor="white",
                    linewidth=1,
                )
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(g, fontsize=11)
            if col == 0:
                ax.set_ylabel(FOUND_NAMES[fnd], fontsize=12)
            ax.text(2, side - 3, f"n = {n}", color="white", fontsize=9)
    fig.suptitle(
        "Mean saliency around the cone (window: 6 × cone height; box: the cone)",
        fontsize=11,
        color=sa.INK_2,
    )
    fig.tight_layout()
    sa.save(fig, FIGURES, "saliency_mean_maps")


def plot_saliency_shares(sal: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=sa.FIGSIZE)
    panels = [
        ("box_share", "Share of saliency on the cone's box"),
        ("ring_share", "Share on the ring around it\n(box grown 3 ×)"),
        ("r50_rel", "Radius holding half the\nsaliency ÷ cone height"),
    ]
    for ax, (col, label) in zip(axes, panels):
        for i, g in enumerate(c.GROUP_NAMES):
            for j, fnd in enumerate((True, False)):
                s = sal.loc[(sal["group"] == g) & (sal["found"] == fnd), col]
                x = i + (j - 0.5) * 0.3
                q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
                ax.plot(
                    [x, x],
                    [q1, q3],
                    color=outcome_colour(fnd),
                    linewidth=6,
                    alpha=0.35,
                    solid_capstyle="butt",
                )
                ax.plot(
                    x,
                    med,
                    "o",
                    color=outcome_colour(fnd),
                    markersize=7,
                    markeredgecolor=sa.SURFACE,
                    label=FOUND_NAMES[fnd] if i == 0 else None,
                )
        ax.set_xticks(range(3), ["small", "medium", "large"])
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
        if col == "r50_rel":
            ax.set_yscale("log", base=2)
    axes[0].legend(loc="upper left", fontsize=10)
    fig.supxlabel("Cone size group; dot: median, bar: middle 50 %", fontsize=11)
    fig.tight_layout()
    sa.save(fig, FIGURES, "saliency_shares")


def plot_occlusion(sal: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=sa.FIGSIZE, sharey=True)
    for ax, (col, label) in zip(
        axes,
        [("logit_no_box", "Cone painted grey"), ("logit_no_ring", "Surroundings painted grey")],
    ):
        d = sal[col] - sal["logit"]
        for i, g in enumerate(c.GROUP_NAMES):
            for j, fnd in enumerate((True, False)):
                s = d[(sal["group"] == g) & (sal["found"] == fnd)]
                x = i + (j - 0.5) * 0.3
                q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
                ax.plot(
                    [x, x],
                    [q1, q3],
                    color=outcome_colour(fnd),
                    linewidth=6,
                    alpha=0.35,
                    solid_capstyle="butt",
                )
                ax.plot(
                    x,
                    med,
                    "o",
                    color=outcome_colour(fnd),
                    markersize=7,
                    markeredgecolor=sa.SURFACE,
                    label=FOUND_NAMES[fnd] if i == 0 else None,
                )
        ax.axhline(0, color=sa.AXIS, linewidth=1)
        ax.set_xticks(range(3), ["small", "medium", "large"])
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Change in the cone's logit")
    axes[0].legend(loc="lower left", fontsize=10)
    fig.supxlabel("Cone size group; dot: median, bar: middle 50 %", fontsize=11)
    fig.tight_layout()
    sa.save(fig, FIGURES, "occlusion")


def plot_saliency_examples(ex: dict[str, np.ndarray], sal: pd.DataFrame) -> None:
    info = sal.set_index("cone")
    cones = ex["example_cone"]
    order = sorted(
        range(len(cones)),
        key=lambda i: (
            c.GROUP_NAMES.index(info.loc[cones[i], "group"]),
            not info.loc[cones[i], "found"],
        ),
    )
    pick = []
    for g in c.GROUP_NAMES:
        for fnd in (True, False):
            pick += [
                i
                for i in order
                if info.loc[cones[i], "group"] == g and info.loc[cones[i], "found"] == fnd
            ][:2]
    fig, axes = plt.subplots(2, len(pick), figsize=(sa.FIGSIZE[0], 2.6))
    for col, i in enumerate(pick):
        row = info.loc[cones[i]]
        axes[0, col].imshow(ex["example_picture"][i])
        s = ex["example_saliency"][i]
        axes[1, col].imshow(ex["example_picture"][i].mean(axis=2), cmap="gray")
        axes[1, col].imshow(s / (s.max() + 1e-12), cmap="magma", alpha=0.75)
        axes[0, col].set_title(
            f"{row['group'].split(',')[0]}\n{FOUND_NAMES[bool(row['found'])]}, {row['score']:.2f}",
            fontsize=8,
            color=outcome_colour(bool(row["found"])),
        )
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.tight_layout()
    sa.save(fig, FIGURES, "saliency_examples")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    sa.style()
    probes = pd.read_csv(RESULTS / "probes.csv")
    cones = pd.read_csv(RESULTS / "cones_phase2.csv")
    knn = pd.read_csv(RESULTS / "neighbours.csv")
    bg = pd.read_csv(c.RUNS / "pca_background.csv")
    blur = pd.read_csv(c.RUNS / "blur_cones.csv")
    plot_colour_probe(probes)
    plot_neighbours(knn)
    plot_pca(cones, bg)
    plot_blur(blur, cones)
    plot_blur_features(blur)
    if (c.RUNS / "bg_coneness.npy").exists():
        plot_coneness(cones, np.load(c.RUNS / "bg_coneness.npy"))
    if (c.RUNS / "saliency.csv").exists():
        sal = pd.read_csv(c.RUNS / "saliency.csv")
        boxes = pd.read_csv(c.RUNS / "cones.csv").set_index("cone").loc[sal["cone"]]
        sal["aspect"] = ((boxes["x1"] - boxes["x0"]) / (boxes["y1"] - boxes["y0"])).to_numpy()
        maps = np.load(c.RUNS / "saliency_maps.npz")
        plot_saliency_maps(sal, maps["maps"])
        plot_saliency_shares(sal)
        plot_occlusion(sal)
        plot_saliency_examples(dict(maps), sal)
    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
