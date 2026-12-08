"""Build `explorer.html`: an interactive map of the model's cone features.

Every dot is a labelled cone, a false detection or a random background box of the test split,
placed by a UMAP projection of its pooled neck P3 feature (the layer that answers for cones under
about 23 px, see H1). Linked views:

- colour the dots by Phase I outcome, team, size, class or the head's score;
- filter by team, outcome and cone height;
- hover for the crop of the cone with its per-level scores (P3, P4, P5);
- click a dot for its 8 nearest neighbours in feature space (other images only), shown as crops
  and ringed on the map;
- box- or lasso-select a region to see the size distribution and outcome mix of that region.

A projection distorts distances, so the nearest neighbours are computed in the full feature space
and the exact centroid distances are in `results/h2_*.csv` (course lecture 3).

    uv run phase2/ai-aided/explorer.py            # writes phase2/ai-aided/explorer.html

The file is self-contained (Plotly is inlined, thumbnails are embedded): about 10 MB.
"""

import argparse
import base64
import json
from pathlib import Path

import analysis
import cone_table
import cv2
import h1_size
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap import UMAP

sa = analysis.size_analysis
CATEGORIES = ["detected", "box off", "wrong class", "missed", "false box", "background"]
CATEGORY_COLOURS = [*sa.OUTCOME_COLOURS, sa.INK_2, "#b9a15a"]
TEAMS = ["amz", "aristurtle", "eufs", "penn"]
CLASSES = ["blue", "yellow", "orange", "large orange", "unknown", "background"]
CLASS_COLOURS = [*sa.CLASS_COLOURS, "#c3c2b7"]
N_POINTS = 6000
THUMB = 40
K = 8
OUT = Path("phase2/ai-aided/explorer.html")


def categories(boxes: pd.DataFrame) -> pd.Series:
    """The Phase I outcome of a cone, 'false box' for a false detection, else 'background'."""
    cone = boxes["source"] == "cone"
    out = np.where(
        cone,
        boxes["outcome"],
        np.where(boxes["source"] == "false", "false box", "background"),
    )
    return pd.Series(out, index=boxes.index)


def stratified_sample(boxes: pd.DataFrame, n: int, seed: int = 0) -> np.ndarray:
    """Sorted row indices: every cone Phase I did not detect, the rest drawn per team and kind."""
    cats = categories(boxes)
    is_cone = boxes["source"] == "cone"
    keep = list(np.where(is_cone & (cats != "detected"))[0])
    rest = boxes.index[~(is_cone & (cats != "detected"))].to_numpy()
    budget = max(n - len(keep), 0)
    groups = boxes.loc[rest].assign(cat=cats.loc[rest]).groupby(["team", "cat"]).indices
    rng = np.random.default_rng(seed)
    total = sum(len(v) for v in groups.values())
    chosen: list[int] = []
    for rows in groups.values():
        share = max(round(budget * len(rows) / total), 1)
        chosen.extend(rng.choice(rest[rows], min(share, len(rows)), replace=False).tolist())
    extra = set(rest.tolist()) - set(chosen)
    while len(keep) + len(chosen) < n and extra:  # top up after rounding
        pick = int(rng.choice(sorted(extra)))
        chosen.append(pick)
        extra.discard(pick)
    chosen = chosen[: max(n - len(keep), 0)]
    return np.sort(np.array(keep + chosen, dtype=int))


def neighbour_lists(x: np.ndarray, images: np.ndarray, k: int = K) -> list[list[int]]:
    """For every row, the k nearest other rows (cosine) that come from a different image."""
    nn = NearestNeighbors(n_neighbors=min(len(x), k + 120), metric="cosine").fit(x)
    _, idx = nn.kneighbors(x)
    out = []
    for i, row in enumerate(idx):
        row = [j for j in row if images[j] != images[i]]
        out.append([int(j) for j in row[:k]])
    return out


def thumbnail(image: np.ndarray, box: np.ndarray, size: int = THUMB) -> str:
    """The cone with context as a small base64 JPEG: a square of about 3 box sides, at least 28 px."""
    h, w = image.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(1.6 * max(box[2] - box[0], box[3] - box[1]), 14.0)
    x0, x1 = round(cx - half), round(cx + half)
    y0, y1 = round(cy - half), round(cy + half)
    pad = max(-x0, -y0, x1 - w, y1 - h, 0)
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT) if pad else image
    crop = padded[y0 + pad : y1 + pad, x0 + pad : x1 + pad]
    small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 55])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_payload(images_dir: Path, n: int = N_POINTS) -> dict:
    boxes, feats = cone_table.load()
    idx = stratified_sample(boxes, n)
    sub = boxes.iloc[idx].reset_index(drop=True)
    cats = categories(sub)
    x = StandardScaler().fit_transform(feats["neck_p3"][idx])
    print(f"UMAP of {len(sub)} points ...", flush=True)
    xy = UMAP(
        n_neighbors=30, min_dist=0.2, metric="cosine", random_state=0, compatibility_layout=True
    ).fit_transform(PCA(n_components=40, random_state=0).fit_transform(x))
    nb = neighbour_lists(x, sub["image"].to_numpy())

    head = h1_size.head_score(feats)[idx]
    peaks = {lv: feats[f"peak_{lv}"][idx].max(axis=1) for lv in analysis.LEVELS}
    thumbs: list[str] = [""] * len(sub)
    for image, rows in sub.groupby("image").indices.items():
        bgr = cv2.imread(str(next(images_dir.glob(f"{image}.*"))))
        assert bgr is not None
        for r in rows:
            b = sub.loc[r, ["x0", "y0", "x1", "y1"]].to_numpy(dtype=float)
            thumbs[int(r)] = thumbnail(bgr, b)
    cls = sub["cls"].where(sub["cls"] >= 0, 5).astype(int)
    return {
        "x": np.round(xy[:, 0], 3).tolist(),
        "y": np.round(xy[:, 1], 3).tolist(),
        "cat": [CATEGORIES.index(c) for c in cats],
        "team": [TEAMS.index(t) for t in sub["team"]],
        "cls": cls.tolist(),
        "h": np.round(sub["height_in"].to_numpy(), 1).tolist(),
        "head": np.round(head, 2).tolist(),
        "p3": np.round(peaks["p3"], 2).tolist(),
        "p4": np.round(peaks["p4"], 2).tolist(),
        "p5": np.round(peaks["p5"], 2).tolist(),
        "image": sub["image"].tolist(),
        "nb": nb,
        "thumb": thumbs,
        "cats": CATEGORIES,
        "catColours": CATEGORY_COLOURS,
        "teams": TEAMS,
        "teamColours": sa.TEAM_COLOURS,
        "classes": CLASSES,
        "classColours": CLASS_COLOURS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, default=Path("data/fsoco5/test/images"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--points", type=int, default=N_POINTS)
    args = parser.parse_args()
    payload = build_payload(args.images, args.points)
    template = Path(__file__).with_name("explorer_template.html").read_text()
    html = template.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*DATA*/", json.dumps(payload))
    args.out.write_text(html)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
