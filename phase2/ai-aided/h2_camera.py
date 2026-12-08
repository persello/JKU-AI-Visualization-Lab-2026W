"""H2 (camera): do cones of the same size look different to the model depending on the team?

Phase I: in the smallest size bin, recall is 0.12 for amz and 0.86 for aristurtle, so size alone
does not explain the misses. Techniques, on the cached per-cone features:

1. Linear probe for the team at a fixed cone size (8 to 16 px), per layer, with a shuffled-label
   control and a height-only baseline. If the camera is readable from the features at equal
   size, the representation carries it.
2. Nearest-neighbour examples and exact distances: the distance between group centroids (team
   x size group) as a heatmap, and what the nearest neighbours of detected and missed small
   cones are (detected cones, background, false boxes), inside the cone's own team. Distances
   are exact, so they do not suffer from the distortion of a 2-D projection.

    uv run phase2/ai-aided/h2_camera.py

Writes `results/h2_*.csv`, `figures/h2_probe.{svg,png}` and `figures/h2_distances.{svg,png}`.
"""

import analysis
import cone_table
import h1_size
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sa = analysis.size_analysis
TEAMS = ["amz", "aristurtle", "eufs", "penn"]
TEAM_COLOUR = dict(zip(TEAMS, sa.TEAM_COLOURS, strict=True))
TEAM_MARKER = dict(zip(TEAMS, sa.TEAM_MARKERS, strict=True))
SIZE_GROUPS = ["small", "medium", "large"]
PROBE_LAYERS = h1_size.PROBE_LAYERS
LAYER_LABELS = ["bb P3", "bb P4", "bb P5", "neck P3", "neck P4", "neck P5"]
KINDS = ["detected", "background", "false"]


def balanced_team_sample(boxes: pd.DataFrame, low: float, high: float, seed: int = 0) -> np.ndarray:
    """Row indices of labelled cones of low to high px, the same number from every team."""
    ok = (boxes["source"] == "cone") & boxes["height_in"].between(low, high)
    rows = boxes[ok]
    n = rows["team"].value_counts().min()
    rng = np.random.default_rng(seed)
    picks = [rng.choice(g.index.to_numpy(), n, replace=False) for _, g in rows.groupby("team")]
    return np.sort(np.concatenate(picks))


def centroid_distances(
    x: np.ndarray, labels: np.ndarray, order: list[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """Cosine distance between the mean feature vectors of the groups (features standardised)."""
    z = StandardScaler().fit_transform(x)
    names = order if order is not None else sorted(set(labels.tolist()))
    centroids = np.stack([z[labels == n].mean(axis=0) for n in names])
    unit = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    dist = 1 - unit @ unit.T
    np.fill_diagonal(dist, 0.0)
    return list(names), dist


def neighbour_composition(
    ref: np.ndarray, kinds: np.ndarray, query: np.ndarray, k: int = 15,
    ref_groups: np.ndarray | None = None, query_groups: np.ndarray | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Share of each reference kind among the k nearest reference boxes of every query box."""
    out = pd.DataFrame(index=range(len(query)), columns=KINDS, dtype=float)
    for kind in KINDS:
        out[kind] = analysis.neighbour_share(
            ref, kinds == kind, query, k=k, ref_groups=ref_groups, query_groups=query_groups
        )
    return out


def shift_summary(names: list[str], dist: np.ndarray) -> pd.DataFrame:
    """Mean centroid distance by cause: other team at the same size, or other size in one team."""
    rows = []
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if j <= i:
                continue
            (team_i, size_i), (team_j, size_j) = ni.split(), nj.split()
            if size_i == size_j:
                rows.append(("camera", size_i, dist[i, j]))
            elif team_i == team_j:
                rows.append(("size", f"{size_i[0].upper()}–{size_j[0].upper()}", dist[i, j]))
    out = pd.DataFrame(rows, columns=["cause", "case", "distance"])
    out = out.groupby(["cause", "case"], sort=False, as_index=False)["distance"].mean()
    order = {"small": 0, "medium": 1, "large": 2, "S–M": 3, "M–L": 4, "S–L": 5}
    return out.sort_values("case", key=lambda c: c.map(order)).reset_index(drop=True)


def team_probe_table(boxes: pd.DataFrame, feats: dict[str, np.ndarray]) -> pd.DataFrame:
    """Balanced accuracy of the team probe per layer at 8 to 16 px, plus controls."""
    idx = balanced_team_sample(boxes, 8, 16)
    team = boxes.loc[idx, "team"].to_numpy()
    groups = boxes.loc[idx, "image"].to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for layer, label in zip(PROBE_LAYERS, LAYER_LABELS, strict=True):
        x = feats[layer][idx]
        rows.append(
            {
                "layer": layer,
                "label": label,
                "accuracy": analysis.cv_probe_accuracy(x, team, groups),
                "shuffled_labels": analysis.cv_probe_accuracy(x, rng.permutation(team), groups),
            }
        )
    height = np.log2(boxes.loc[idx, "height_in"].to_numpy())[:, None]
    baseline = analysis.cv_probe_accuracy(height, team, groups)
    return pd.DataFrame(rows).assign(height_only=baseline, n_per_team=len(idx) // len(TEAMS))


def team_score_profile(boxes: pd.DataFrame, feats: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per team and size bin: cones, recall (Phase I outcome) and the median head score."""
    cones = boxes[boxes["source"] == "cone"].copy()
    cones["head"] = h1_size.head_score(feats)[cones.index]
    cones["detected"] = cones["outcome"] == "detected"
    rows = []
    for (team, b), g in cones.groupby(["team", "bin"]):
        if len(g) >= sa.MIN_CONES:
            rows.append(
                {
                    "team": team,
                    "bin": b,
                    "n": len(g),
                    "height": g["height_in"].median(),
                    "recall": g["detected"].mean(),
                    "median_head_score": g["head"].median(),
                }
            )
    return pd.DataFrame(rows)


def distance_groups(boxes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows of labelled cones, and their 'team / size group' label."""
    rows = np.where(boxes["source"] == "cone")[0]
    cones = boxes.iloc[rows]
    sg = analysis.size_group(cones["height_in"])
    return rows, (cones["team"] + " " + sg).to_numpy()


def neighbour_table(boxes: pd.DataFrame, feats: dict[str, np.ndarray], k: int = 15) -> pd.DataFrame:
    """What the nearest neighbours of small cones are, inside the cone's own team.

    Reference: detected cones, background boxes and false boxes of 6 to 16 px (same team, other
    images). Query: detected and missed cones of 6 to 16 px.
    """
    x = StandardScaler().fit_transform(feats["neck_p3"])
    x = PCA(n_components=40, random_state=0).fit_transform(x)
    size = boxes["height_in"].between(6, 16).to_numpy()
    kind = np.select(
        [
            (boxes["source"] == "cone") & (boxes["outcome"] == "detected"),
            boxes["source"] == "background",
            boxes["source"] == "false",
        ],
        KINDS,
        "other",
    )
    is_ref = size & (kind != "other")
    query_mask = size & (boxes["source"] == "cone") & boxes["outcome"].isin(["detected", "missed"])
    images = boxes["image"].to_numpy()
    rows = []
    for team in TEAMS:
        in_team = (boxes["team"] == team).to_numpy()
        ref = np.where(is_ref & in_team)[0]
        query = np.where(query_mask & in_team)[0]
        comp = neighbour_composition(
            x[ref], kind[ref], x[query], k=k, ref_groups=images[ref], query_groups=images[query]
        )
        comp["outcome"] = boxes["outcome"].to_numpy()[query]
        for outcome, g in comp.groupby("outcome"):
            rows.append({"team": team, "outcome": outcome, "n": len(g)} | g[KINDS].mean().to_dict())
    return pd.DataFrame(rows)


def plot_probe(profile: pd.DataFrame, probes: pd.DataFrame, ax_left: Axes, ax_right: Axes) -> None:
    for team in TEAMS:
        p = profile[profile["team"] == team]
        ax_left.plot(
            p["height"], p["median_head_score"], color=TEAM_COLOUR[team], marker=TEAM_MARKER[team],
            ms=5, label=team,
        )  # fmt: skip
    ax_left.axhline(sa.THRESHOLD, color=sa.MUTED, lw=1.2, ls=(0, (4, 3)))
    ax_left.set_ylim(0, 1)
    ax_left.set_ylabel("Median class score under the cone")
    sa.log_height_axis(ax_left)
    ax_left.legend(loc="center right", fontsize=10)

    pos = np.arange(len(probes))
    ax_right.bar(pos, probes["accuracy"], width=0.62, color="#6250d6", edgecolor=sa.SURFACE, linewidth=2, zorder=3)  # fmt: skip
    ax_right.plot(pos, probes["shuffled_labels"], color=sa.MUTED, marker="o", ms=5, lw=0, zorder=4, label="shuffled labels")  # fmt: skip
    ax_right.axhline(0.25, color=sa.MUTED, lw=1.2, ls=(0, (4, 3)))
    ax_right.axhline(probes["height_only"].iloc[0], color=sa.INK, lw=1.2, ls=(0, (1, 2)))
    ax_right.text(5.45, 0.25 - 0.04, "chance", color=sa.MUTED, fontsize=10, ha="left")
    ax_right.text(5.45, probes["height_only"].iloc[0] + 0.012, "height only", color=sa.INK_2, fontsize=10, ha="left")  # fmt: skip
    for p, acc in zip(pos, probes["accuracy"], strict=True):
        ax_right.text(
            float(p), float(acc) + 0.015, f"{acc:.2f}", ha="center", fontsize=10, color=sa.INK_2
        )
    ax_right.set_xticks(pos, probes["label"], fontsize=10)
    ax_right.set_ylim(0, 1)
    ax_right.set_xlim(-0.6, 6.7)
    ax_right.set_ylabel("Team readable from features (8–16 px)")
    ax_right.grid(axis="x", visible=False)


def plot_distances(
    shifts: pd.DataFrame, neighbours: pd.DataFrame, ax_left: Axes, ax_right: Axes
) -> None:
    colour = {"camera": "#6250d6", "size": "#0b5cad"}
    labels = {
        ("camera", "small"): "other team,\nsmall cones",
        ("camera", "medium"): "other team,\nmedium",
        ("camera", "large"): "other team,\nlarge",
        ("size", "S–M"): "same team,\nsmall vs medium",
        ("size", "M–L"): "same team,\nmedium vs large",
        ("size", "S–L"): "same team,\nsmall vs large",
    }
    y = np.arange(len(shifts))[::-1]
    ax_left.barh(y, shifts["distance"], height=0.66, color=[colour[c] for c in shifts["cause"]], edgecolor=sa.SURFACE, linewidth=2, zorder=3)  # fmt: skip
    for yi, d in zip(y, shifts["distance"], strict=True):
        ax_left.text(
            float(d) + 0.03,
            float(yi),
            f"{d:.2f}",
            va="center",
            fontsize=10,
            color=sa.INK_2,
            bbox={"facecolor": sa.SURFACE, "edgecolor": "none", "pad": 1.5},
            zorder=4,
        )
    ax_left.set_yticks(y, [labels[(c, k)] for c, k in zip(shifts["cause"], shifts["case"], strict=True)], fontsize=10)  # fmt: skip
    ax_left.set_xlim(0, 2.0)
    ax_left.set_xlabel("Distance between group centroids (neck P3)")
    ax_left.grid(axis="y", visible=False)

    width = 0.38
    outcome_colour = {"detected": sa.MUTED, "missed": sa.OUTCOME_COLOURS[3]}
    for o, (outcome, c) in enumerate(outcome_colour.items()):
        g = neighbours[neighbours["outcome"] == outcome].set_index("team").reindex(TEAMS)
        x = np.arange(len(TEAMS)) + (o - 0.5) * width
        share = g["background"] + g["false"]
        ax_right.bar(x, share, width=width * 0.92, color=c, edgecolor=sa.SURFACE, linewidth=2, label=outcome, zorder=3)  # fmt: skip
        for xi, v in zip(x, share, strict=True):
            ax_right.text(
                float(xi), float(v) + 0.012, f"{v:.2f}", ha="center", fontsize=9, color=sa.INK_2
            )
    ax_right.set_xticks(range(len(TEAMS)), TEAMS, fontsize=10)
    ax_right.set_ylim(0, 0.6)
    ax_right.set_ylabel("Nearest neighbours that are not cones")
    ax_right.grid(axis="x", visible=False)
    ax_right.legend(loc="upper right", fontsize=10)


def main() -> None:
    boxes, feats = cone_table.load()
    analysis.RESULTS.mkdir(parents=True, exist_ok=True)
    sa.style()

    profile = team_score_profile(boxes, feats)
    profile.to_csv(analysis.RESULTS / "h2_team_scores.csv", index=False)
    probes = team_probe_table(boxes, feats)
    probes.to_csv(analysis.RESULTS / "h2_team_probe.csv", index=False)
    print(probes.round(3).to_string(index=False))
    fig, (a, b) = plt.subplots(1, 2, figsize=sa.FIGSIZE, constrained_layout=True)
    plot_probe(profile, probes, a, b)
    analysis.save_figure(fig, "h2_probe")
    plt.close(fig)

    rows, labels = distance_groups(boxes)
    order = [f"{t} {s}" for t in TEAMS for s in SIZE_GROUPS]
    names, dist = centroid_distances(feats["neck_p3"][rows], labels, order)
    pd.DataFrame(dist, index=names, columns=names).to_csv(analysis.RESULTS / "h2_centroid_distance.csv")  # fmt: skip
    neighbours = neighbour_table(boxes, feats)
    neighbours.to_csv(analysis.RESULTS / "h2_neighbours.csv", index=False)
    print(neighbours.round(3).to_string(index=False))
    shifts = shift_summary(names, dist)
    shifts.to_csv(analysis.RESULTS / "h2_shifts.csv", index=False)
    print(shifts.round(3).to_string(index=False))
    fig, (a, b) = plt.subplots(1, 2, figsize=sa.FIGSIZE, constrained_layout=True)
    plot_distances(shifts, neighbours, a, b)
    analysis.save_figure(fig, "h2_distances")
    plt.close(fig)


if __name__ == "__main__":
    main()
