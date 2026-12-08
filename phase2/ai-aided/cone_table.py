"""Build the per-box feature table that every Phase II analysis reads.

One row per labelled cone, per false detection and per random background box of the Phase I
test run (4 teams, 962
images). The outcomes come from the Phase I matching in `phase1/human-only/size_analysis.py`
(same IoU 0.5, confidence 0.25, same size definition: box height at the 1280 px model input),
so the Phase II groups are the Phase I groups.

    uv run phase2/ai-aided/cone_table.py            # writes runs/phase2/{boxes.csv,features.npz}

`boxes.csv` has one row per box (`source` is `cone`, `false` or `background`), `features.npz`
the pooled features in the same order (see `cone_pass.POOLED` and `cone_pass.PEAKS`). Both stay
out of git.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import cone_pass
import features
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase1" / "human-only"))
import size_analysis

OUT = Path("runs/phase2")
CONF = size_analysis.THRESHOLD
# Kept boxes that are not a cone of the right class: a box on background or off its cone.
FALSE_KINDS = ("background", "box off", "wrong class")


def select_false(pred: pd.DataFrame, conf: float = CONF) -> pd.DataFrame:
    """The kept (confidence >= conf) boxes that Phase I did not count as a correct detection."""
    kept = pred["conf"] >= conf
    return pred[kept & pred["kind"].isin(FALSE_KINDS)].copy()


def sample_background(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    images: pd.DataFrame,
    per_image: int = 6,
    seed: int = 0,
) -> pd.DataFrame:
    """Random boxes on background, as tall as the cones of the same image.

    A box is kept when it overlaps no labelled cone and no kept detection (IoU 0). These are
    the reference for "what background looks like" in feature space; a cone is not a cone to
    the detector when its features sit among them.
    """
    rng = np.random.default_rng(seed)
    kept = pred[pred["conf"] >= CONF]
    gt_by_image = gt.groupby("image").indices
    kept_by_image = kept.groupby("image").indices
    rows = []
    for image, width, height in images[["image", "width", "height"]].itertuples(index=False):
        cones = gt.iloc[gt_by_image.get(image, [])]
        others = np.concatenate(
            [
                cones[["x0", "y0", "x1", "y1"]].to_numpy(),
                kept.iloc[kept_by_image.get(image, [])][["x0", "y0", "x1", "y1"]].to_numpy(),
            ]
        )
        heights = (cones["y1"] - cones["y0"]).to_numpy() if len(cones) else np.array([height / 20])
        for _ in range(per_image):
            for _try in range(30):
                h = float(rng.choice(heights))
                w = 0.7 * h  # cones are about 0.7 times as wide as tall
                x0 = rng.uniform(0, max(width - w, 1))
                y0 = rng.uniform(0, max(height - h, 1))
                box = np.array([[x0, y0, x0 + w, y0 + h]])
                if len(others) == 0 or size_analysis.iou_matrix(box, others).max() == 0:
                    rows.append((image, x0, y0, x0 + w, y0 + h))
                    break
    bg = pd.DataFrame(rows, columns=["image", "x0", "y0", "x1", "y1"])
    bg = size_analysis.add_size(bg, images)
    return bg.assign(source="background", cls=-1, conf=np.nan, outcome="", given_as=-1, kind="")


def phase1_tables(root: Path = Path(".")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Phase I's labelled cones, predictions (every box down to confidence 0.001) and images.

    The cones carry `outcome`, `match_conf` and `given_as`, the predictions `kind` and `gt`, from
    `size_analysis.match`.
    """
    images = size_analysis.load_images(root / "runs/phase1/test/images.csv")
    gt = size_analysis.add_size(
        size_analysis.load_ground_truth(root / "data/fsoco5/test/labels", images), images
    )
    pred = size_analysis.add_size(pd.read_csv(root / "runs/phase1/test/predictions.csv"), images)
    size_analysis.match(gt, pred)
    return gt, pred, images


def phase1_boxes(root: Path = Path(".")) -> pd.DataFrame:
    """Labelled cones, false detections and background boxes, with their Phase I outcome."""
    gt, pred, images = phase1_tables(root)
    cones = gt.assign(source="cone", kind="", conf=gt["match_conf"])
    false = select_false(pred).assign(source="false", outcome="", given_as=-1)
    cols = [
        "image", "team", "source", "cls", "conf", "outcome", "given_as", "kind",
        "x0", "y0", "x1", "y1", "height_in", "bin",
    ]  # fmt: skip
    background = sample_background(gt, pred, images)
    boxes = pd.concat([cones[cols], false[cols], background[cols]], ignore_index=True)
    boxes.insert(0, "box_id", np.arange(len(boxes)))
    return boxes


def build(
    boxes: pd.DataFrame, images_dir: Path, device: str | None = None
) -> dict[str, np.ndarray]:
    """Run the detector once per image and pool the features under every box of that image."""
    model = features.load_model(device=device)
    parts: dict[str, list[np.ndarray]] = {}
    order: list[np.ndarray] = []
    groups = boxes.groupby("image").indices
    for n, (image, idx) in enumerate(groups.items()):
        path = next(images_dir.glob(f"{image}.*"))
        pooled = cone_pass.pool_image(model, path, boxes.iloc[idx])
        for name, value in pooled.items():
            parts.setdefault(name, []).append(value)
        order.append(idx)
        if n % 100 == 0:
            print(f"  {n}/{len(groups)} images", flush=True)
    perm = np.argsort(np.concatenate(order))
    return {name: np.concatenate(v)[perm] for name, v in parts.items()}


def load(out: Path = OUT) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The cached table: boxes and the pooled features (same row order)."""
    boxes = pd.read_csv(out / "boxes.csv", keep_default_na=False, na_values=[""])
    with np.load(out / "features.npz") as z:
        return boxes, {k: z[k] for k in z.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--images", type=Path, default=Path("data/fsoco5/test/images"))
    parser.add_argument("--device", default=features.default_device())
    parser.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    args = parser.parse_args()

    if (args.out / "features.npz").exists() and not args.force:
        print(f"{args.out} already has the table; use --force to rebuild")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = phase1_boxes()
    print(f"{len(boxes)} boxes: {boxes['source'].value_counts().to_dict()}")
    feats = build(boxes, args.images, args.device)
    boxes.to_csv(args.out / "boxes.csv", index=False)
    arrays: dict[str, Any] = dict(feats)  # np.savez types its keyword arguments loosely
    np.savez(args.out / "features.npz", **arrays)
    print(f"wrote {args.out}/boxes.csv and features.npz")


if __name__ == "__main__":
    main()
