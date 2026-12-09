"""Where does the model look for a cone? Gradient saliency and occlusion, found against missed cones.

A sample of labelled test cones is drawn: up to PER_CELL cones for every size group and outcome
(found: detected; not found: missed or box off). For each cone the target is the head's best
attempt at it (common.target_anchors), and

- saliency: |gradient x input| of that anchor's logit for the cone's class, summed over colour
  channels. We measure which share of it falls on the cone's box, on the ring around it (the box
  grown to 3 x its size) and further away, and the radius that holds half of it.
- occlusion: the cone's box, or the ring around it, is painted grey (114, the padding colour) and
  the change in the same anchor's logit is measured.

Writes runs/phase2/saliency.csv, and runs/phase2/saliency_maps.npz with the mean saliency around
the cone (a window of 6 x the cone's height, resized to 48 x 48) and a few example crops.
"""

import argparse

import common as c
import cv2
import numpy as np
import pandas as pd
import torch

PER_CELL = 150
MIN_HEIGHT = 4.0  # px at the model input
WINDOW = 6  # window side, in cone heights
GRID = 48
EXAMPLES = 4  # example crops kept per size group and outcome
EXAMPLE_SIDE = 64  # px at the model input


def draw_sample(gt: pd.DataFrame, per_cell: int, rng: np.random.Generator) -> pd.DataFrame:
    gt = gt[(gt["height_in"] >= MIN_HEIGHT) & gt["outcome"].isin(["detected", "missed", "box off"])]
    parts = []
    for (_, _), rows in gt.groupby(["group", "found"]):
        parts.append(rows.sample(min(per_cell, len(rows)), random_state=rng.integers(1 << 31)))
    return pd.concat(parts)


def crop(image: np.ndarray, cx: float, cy: float, side: float, out: int) -> np.ndarray:
    """A square crop of side `side` around (cx, cy), resized to out x out; outside is zero."""
    m = cv2.getAffineTransform(
        np.float32(
            [
                [cx - side / 2, cy - side / 2],
                [cx + side / 2, cy - side / 2],
                [cx - side / 2, cy + side / 2],
            ]
        ),
        np.float32([[0, 0], [out, 0], [0, out]]),
    )
    return cv2.warpAffine(image, m, (out, out), flags=cv2.INTER_AREA, borderValue=0)


def regions(box: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of the cone's box and of the ring around it (box grown 3 x, minus the box)."""
    h, w = shape
    x0, y0, x1, y1 = box
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
    grown = (np.abs(xs - cx) < 1.5 * bw) & (np.abs(ys - cy) < 1.5 * bh)
    # A box under one pixel still gets the pixel it sits in.
    if not inside.any():
        inside[min(int(cy), h - 1), min(int(cx), w - 1)] = True
    return inside, grown & ~inside


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-cell", type=int, default=PER_CELL)
    args = parser.parse_args()

    gt, _ = c.load_cones()
    rng = np.random.default_rng(0)
    sample = draw_sample(gt, args.per_cell, rng)
    print(f"{len(sample)} cones in {sample['image'].nunique()} images")
    model = c.load_model()
    probe = c.Probe(model, [])

    rows, maps, examples = [], [], []
    kept: dict[tuple[str, bool], int] = {}
    for n, (image, cones) in enumerate(sample.groupby("image"), start=1):
        bgr = cv2.imread(str(c.image_path(image)))
        picture, scale = c.letterbox(bgr)
        x = c.to_tensor(picture).requires_grad_(True)
        shape = (x.shape[2], x.shape[3])
        boxes, logits = probe(x)
        gt_boxes = cones[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) * scale
        gb = torch.from_numpy(gt_boxes).to(x.device)
        cls = torch.from_numpy(cones["cls"].to_numpy()).to(x.device)
        anchor, score, iou = c.target_anchors(boxes.detach(), logits.detach(), gb, cls)

        for k, cone in enumerate(cones.itertuples()):
            logit = logits[anchor[k], cls[k]]
            (grad,) = torch.autograd.grad(logit, x, retain_graph=k < len(cones) - 1)
            sal = (grad * x).abs().sum(dim=1)[0].detach().cpu().numpy()
            box = gt_boxes[k]
            inside, ring = regions(box, shape)
            total = sal.sum() + 1e-12
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            height = max(box[3] - box[1], 1.0)
            ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
            dist = np.hypot(xs - cx, ys - cy).ravel()
            order = np.argsort(dist)
            cum = np.cumsum(sal.ravel()[order]) / total
            r50 = dist[order][np.searchsorted(cum, 0.5)]
            window = crop(sal, cx, cy, WINDOW * height, GRID)
            maps.append(window / (window.sum() + 1e-12))
            rows.append(
                {
                    "cone": cone.cone,
                    "image": image,
                    "cls": cone.cls,
                    "group": cone.group,
                    "found": cone.found,
                    "outcome": cone.outcome,
                    "height_in": cone.height_in,
                    "score": float(score[k]),
                    "logit": float(logit),
                    "iou": float(iou[k]),
                    "level": int(c.anchor_level(anchor[k : k + 1].cpu().numpy(), shape)[0]),
                    "box_share": float(sal[inside].sum() / total),
                    "ring_share": float(sal[ring].sum() / total),
                    "box_area_share": float(inside.sum() / sal.size),
                    "r50": float(r50),
                    "r50_rel": float(r50 / height),
                }
            )
            key = (cone.group, bool(cone.found))
            if kept.get(key, 0) < EXAMPLES:
                kept[key] = kept.get(key, 0) + 1
                side = max(EXAMPLE_SIDE, WINDOW * height)
                examples.append(
                    {
                        "cone": cone.cone,
                        "picture": crop(picture[:, :, ::-1].copy(), cx, cy, side, 96),
                        "saliency": crop(sal, cx, cy, side, 96),
                    }
                )

        # Occlusion: paint the box, then the ring, grey, and read the same anchors again.
        with torch.no_grad():
            for name in ("box", "ring"):
                for k in range(len(cones)):
                    p = picture.copy()
                    inside, ring = regions(gt_boxes[k], shape)
                    p[inside if name == "box" else ring] = 114
                    _, lg = probe(c.to_tensor(p))
                    rows[len(rows) - len(cones) + k][f"logit_no_{name}"] = float(
                        lg[anchor[k], cls[k]]
                    )
        if n % 50 == 0:
            print(f"{n} images, {len(rows)} cones")

    out = pd.DataFrame(rows)
    out.to_csv(c.RUNS / "saliency.csv", index=False)
    np.savez(
        c.RUNS / "saliency_maps.npz",
        cone=out["cone"].to_numpy(),
        maps=np.stack(maps).astype(np.float32),
        example_cone=np.array([e["cone"] for e in examples]),
        example_picture=np.stack([e["picture"] for e in examples]),
        example_saliency=np.stack([e["saliency"] for e in examples]).astype(np.float32),
    )
    print(f"wrote {c.RUNS / 'saliency.csv'} and {c.RUNS / 'saliency_maps.npz'}")
    print(out.groupby(["group", "found"])[["box_share", "ring_share", "r50_rel"]].median())


if __name__ == "__main__":
    main()
