"""H3 (blur): where in the network does motion blur break the cone representation?

Phase I: blur as long as a cone is wide removes it (recall 0.32 for small cones at 8 px of
sideways blur, 0.005 at 16 px), sideways blur is worse than vertical for small cones, and 16 px of
vertical blur doubles the false boxes (precision 0.52). Here the same blur (a line of 4, 8 or
16 px, applied after resizing to the 1280 px model input) is run on 120 test images (30 per team)
and the features under every labelled cone are compared with the sharp ones.

Techniques:
1. Layer-wise similarity of the pooled features, sharp against blurred (cosine per cone and
   linear CKA over cones), from the backbone to the FPN outputs: the layer where it breaks.
2. Nearest-neighbour examples for the false boxes that vertical blur creates: are they close to
   real cones, to background, or to the model's sharp false boxes?

    uv run phase2/ai-aided/h3_blur.py

Writes `results/h3_*.csv`, `figures/h3_layers.{svg,png}` and `figures/h3_streaks.{svg,png}`.
"""

from pathlib import Path

import analysis
import cone_pass
import cone_table
import cv2
import features
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

sa = analysis.size_analysis
DIRECTIONS = ("horizontal", "vertical")
LENGTHS = (4, 8, 16)
CONDITIONS = [("none", 0)] + [(d, n) for d in DIRECTIONS for n in LENGTHS]
LAYERS = list(cone_pass.POOLED)
LAYER_LABELS = ["bb P3", "bb P4", "bb P5", "neck P3", "neck P4", "neck P5"]
LENGTH_COLOURS = {4: "#9ec2ee", 8: "#3f86d8", 16: "#0b3f80"}
IMAGES_PER_TEAM = 30
KINDS = ["detected cone", "background", "false box"]
KIND_COLOURS = ["#1baf7a", sa.MUTED, sa.OUTCOME_COLOURS[3]]


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of `a` with the same row of `b`."""
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(den, 1e-12)


def sample_images(images: pd.DataFrame, per_team: int, seed: int = 0) -> list[str]:
    """The same number of images from every team, reproducibly."""
    rng = np.random.default_rng(seed)
    picked = []
    for _, g in images.groupby("team"):
        names = np.sort(g["image"].to_numpy())
        picked.extend(rng.choice(names, min(per_team, len(names)), replace=False).tolist())
    return sorted(picked)


def condition_label(direction: str, length: int) -> str:
    return "sharp" if direction == "none" else f"{direction} {length} px"


def unmatched_detections(dets: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Detections that overlap no labelled cone (IoU below 0.1): the boxes Phase I calls false."""
    if len(dets) == 0 or len(gt) == 0:
        return dets
    iou = sa.iou_matrix(
        dets[["x0", "y0", "x1", "y1"]].to_numpy(), gt[["x0", "y0", "x1", "y1"]].to_numpy()
    )
    return dets[iou.max(axis=1) < sa.NEAR_IOU]


def run_condition(
    model: nn.Module,
    images_dir: Path,
    gt: pd.DataFrame,
    names: list[str],
    direction: str,
    length: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Blur every image, run the detector, and pool under the labelled cones and the detections.

    Returns the pooled features of the cones (in `gt` order, for the cones of `names`), the
    false detections with their pooled neck P3 feature (`f0`..), and for every cone whether a
    box of its class with IoU 0.5 was kept (`detected`), plus a frame of the cones' rows.
    """
    pooled_parts: dict[str, list[np.ndarray]] = {}
    detected_parts: list[np.ndarray] = []
    false_rows: list[pd.DataFrame] = []
    cone_rows: list[pd.DataFrame] = []
    by_image = gt.groupby("image").indices
    for name in names:
        path = next(images_dir.glob(f"{name}.*"))
        img = cv2.imread(str(path))
        assert img is not None
        h, w = img.shape[:2]
        s = features.IMGSZ / max(h, w)
        resized = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        feats, preds, lb = features.extract(model, cone_pass.blur(resized, length, direction))
        cones = gt.iloc[by_image.get(name, [])]
        boxes = cones[["x0", "y0", "x1", "y1"]] * s
        pooled = cone_pass.pool_features(feats, lb, boxes)
        for key, value in pooled.items():
            pooled_parts.setdefault(key, []).append(value)
        det = features.detect(preds).numpy()
        det_xyxy = lb.to_original(det[:, :4])
        dets = pd.DataFrame(det_xyxy, columns=["x0", "y0", "x1", "y1"])
        dets["conf"], dets["cls"] = det[:, 4], det[:, 5].astype(int)
        same = (
            sa.iou_matrix(dets[["x0", "y0", "x1", "y1"]].to_numpy(), boxes.to_numpy()) >= sa.IOU
        ) & (dets["cls"].to_numpy()[:, None] == cones["cls"].to_numpy()[None, :])
        detected_parts.append(same.any(axis=0) if len(dets) else np.zeros(len(cones), bool))
        cone_rows.append(cones.assign(image=name))
        stray = unmatched_detections(dets, boxes)
        if len(stray):
            stray_feats = cone_pass.pool_features(feats, lb, stray)["neck_p3"]
            frame = stray[["x0", "y0", "x1", "y1", "conf"]].reset_index(drop=True)
            frame["image"] = name
            false_rows.append(pd.concat([frame, pd.DataFrame(stray_feats).add_prefix("f")], axis=1))
    pooled_all = {k: np.concatenate(v) for k, v in pooled_parts.items()}
    false = pd.concat(false_rows, ignore_index=True) if false_rows else pd.DataFrame()
    return (
        pooled_all,
        false,
        np.concatenate(detected_parts),
        pd.concat(cone_rows, ignore_index=True),
    )


def layer_table(
    sharp: dict[str, np.ndarray],
    blurred: dict[str, np.ndarray],
    size: pd.Series,
    detected: np.ndarray,
    label: str,
) -> pd.DataFrame:
    """Per size group and layer: mean cosine to the sharp feature and linear CKA."""
    rows = []
    groups = analysis.size_group(size)
    for group in ("small", "medium", "large"):
        m = (groups == group).to_numpy()
        for layer in LAYERS:
            rows.append(
                {
                    "condition": label,
                    "group": group,
                    "layer": layer,
                    "n": int(m.sum()),
                    "cosine": float(row_cosine(sharp[layer][m], blurred[layer][m]).mean()),
                    "cka": cone_pass.linear_cka(sharp[layer][m], blurred[layer][m]),
                    "recall": float(detected[m].mean()),
                }
            )
    return pd.DataFrame(rows)


def streak_composition(
    boxes: pd.DataFrame,
    feats: dict[str, np.ndarray],
    queries: dict[str, pd.DataFrame],
    k: int = 15,
) -> pd.DataFrame:
    """Nearest-neighbour makeup of groups of false boxes in the sharp neck P3 feature space.

    Reference: detected cones, background boxes and false boxes (all sizes) of the full test
    table; boxes of the query's own image are skipped.
    """
    scaler = StandardScaler().fit(feats["neck_p3"])
    pca = PCA(n_components=40, random_state=0).fit(scaler.transform(feats["neck_p3"]))
    ref_kind = np.select(
        [
            (boxes["source"] == "cone") & (boxes["outcome"] == "detected"),
            boxes["source"] == "background",
            boxes["source"] == "false",
        ],
        KINDS,
        "other",
    )
    keep = ref_kind != "other"
    ref = pca.transform(scaler.transform(feats["neck_p3"][keep]))
    kinds, images = ref_kind[keep], boxes["image"].to_numpy()[keep]
    rows = []
    for name, q in queries.items():
        cols = [c for c in q.columns if c.startswith("f") and c[1:].isdigit()]
        x = pca.transform(scaler.transform(q[cols].to_numpy()))
        for kind in KINDS:
            share = analysis.neighbour_share(
                ref, kinds == kind, x, k=k, ref_groups=images, query_groups=q["image"].to_numpy()
            )
            rows.append(
                {"query": name, "kind": kind, "share": float(np.nanmean(share)), "n": len(q)}
            )
    return pd.DataFrame(rows)


def plot_layers(table: pd.DataFrame, axes: list[Axes]) -> None:
    for ax, direction in zip(axes, DIRECTIONS, strict=True):
        for length in LENGTHS:
            t = table[
                (table["condition"] == condition_label(direction, length))
                & (table["group"] == "small")
            ]
            t = t.set_index("layer").loc[LAYERS]
            ax.plot(range(len(LAYERS)), t["cosine"], color=LENGTH_COLOURS[length], marker="o", ms=5, label=f"{length} px")  # fmt: skip
        ax.set_xticks(range(len(LAYERS)), LAYER_LABELS, fontsize=9)
        ax.set_xlim(-0.35, len(LAYERS) - 0.45)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{direction} blur", fontsize=12, color=sa.INK_2, loc="left")
    axes[0].set_ylabel("Cosine to the sharp feature (cones < 11 px)")
    axes[1].legend(loc="lower left", fontsize=10, title="blur length", title_fontsize=10)


def plot_streaks(comp: pd.DataFrame, ax: Axes) -> None:
    queries = list(dict.fromkeys(comp["query"]))
    left = np.zeros(len(queries))
    for kind, colour in zip(KINDS, KIND_COLOURS, strict=True):
        share = comp[comp["kind"] == kind].set_index("query").loc[queries, "share"].to_numpy()
        ax.barh(range(len(queries)), share, left=left, color=colour, edgecolor=sa.SURFACE, linewidth=2, label=kind, height=0.62, zorder=3)  # fmt: skip
        for i, (s, lft) in enumerate(zip(share, left, strict=True)):
            if s > 0.07:
                ax.text(lft + s / 2, i, f"{s:.0%}", ha="center", va="center", fontsize=10, color="white")  # fmt: skip
        left += share
    n = comp.drop_duplicates("query").set_index("query")["n"]
    ax.set_yticks(range(len(queries)), [f"{q}\n(n = {n[q]:,})" for q in queries], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Makeup of the 15 nearest neighbours (neck P3)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=10)


def main() -> None:
    boxes, feats = cone_table.load()
    gt, _pred, images = cone_table.phase1_tables()
    names = sample_images(images, IMAGES_PER_TEAM)
    gt = gt[gt["image"].isin(names)].reset_index(drop=True)
    print(f"{len(names)} images, {len(gt)} cones")
    model = features.load_model()
    images_dir = Path("data/fsoco5/test/images")

    runs = {}
    for direction, length in CONDITIONS:
        label = condition_label(direction, length)
        runs[label] = run_condition(model, images_dir, gt, names, direction, length)
        print(f"  {label}: {len(runs[label][1])} false boxes", flush=True)

    sharp_pooled = runs["sharp"][0]
    tables = [
        layer_table(sharp_pooled, pooled, cones["height_in"], detected, label)
        for label, (pooled, _, detected, cones) in runs.items()
    ]
    table = pd.concat(tables, ignore_index=True)
    analysis.RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(analysis.RESULTS / "h3_layers.csv", index=False)
    summary = table[table["layer"] == "neck_p3"][
        ["condition", "group", "n", "recall", "cosine", "cka"]
    ]
    print(summary.round(3).to_string(index=False))

    queries = {}
    for label in ("sharp", "horizontal 16 px", "vertical 16 px"):
        false = runs[label][1]
        queries[f"{label} false boxes"] = false
    comp = streak_composition(boxes, feats, queries)
    comp.to_csv(analysis.RESULTS / "h3_streaks.csv", index=False)
    print(comp.round(3).to_string(index=False))

    sa.style()
    fig, axes = plt.subplots(1, 2, figsize=sa.FIGSIZE, sharey=True, constrained_layout=True)
    plot_layers(table, list(axes))
    analysis.save_figure(fig, "h3_layers")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=sa.FIGSIZE, constrained_layout=True)
    plot_streaks(comp, ax)
    analysis.save_figure(fig, "h3_streaks")
    plt.close(fig)


if __name__ == "__main__":
    main()
