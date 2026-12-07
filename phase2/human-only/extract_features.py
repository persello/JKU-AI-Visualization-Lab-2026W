"""Read the model's internal features at every labelled test cone and at background points.

For every test image, the model runs once; at the centre of each labelled cone, and at 20 random
background points per image, the outputs of the layers in common.LAYERS are sampled. For each cone
we also keep the head's best attempt at it (see common.target_anchors): its score and its level.

With --blur, a quarter of the images is run again under horizontal motion blur of 4 to 32 px (the
lengths of the Phase I blur test), so that the features of the same cone can be compared.

Writes runs/phase2/features.npz (sharp) and runs/phase2/blur.npz.
"""

import argparse

import common as c
import cv2
import numpy as np
import torch

BACKGROUND_PER_IMAGE = 20
BLUR_LENGTHS = [0, 4, 8, 16, 32]
BLUR_EVERY = 4  # every 4th image is used for the blur run


def line_kernel(length: int) -> np.ndarray:
    """Horizontal averaging kernel: the image of a camera moving `length` px (as in Phase I)."""
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1
    return kernel / kernel.sum()


@torch.no_grad()
def run_image(
    probe: c.Probe,
    picture: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    points: np.ndarray,
) -> dict[str, np.ndarray]:
    x = c.to_tensor(picture)
    shape = (x.shape[2], x.shape[3])
    boxes, logits = probe(x)
    out: dict[str, np.ndarray] = {}
    if len(gt_boxes):
        gb = torch.from_numpy(gt_boxes).float().to(x.device)
        anchor, score, iou = c.target_anchors(
            boxes, logits, gb, torch.from_numpy(gt_cls).to(x.device)
        )
        out["score"] = score.cpu().numpy()
        out["iou"] = iou.cpu().numpy()
        out["level"] = c.anchor_level(anchor.cpu().numpy(), shape)
        centres = (gb[:, :2] + gb[:, 2:]) / 2
    else:
        centres = torch.zeros((0, 2), device=x.device)
    bg = torch.from_numpy(points).to(x.device)
    for layer in c.LAYERS:
        feature = probe.outputs[layer]
        out[f"cone_{layer}"] = c.sample_at(feature, centres, shape).half().cpu().numpy()
        out[f"bg_{layer}"] = c.sample_at(feature, bg, shape).half().cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blur", action="store_true", help="also run the blur experiment")
    args = parser.parse_args()

    gt, images = c.load_cones()
    model = c.load_model()
    probe = c.Probe(model, list(c.LAYERS))
    rng = np.random.default_rng(0)
    by_image = gt.groupby("image").indices
    c.RUNS.mkdir(parents=True, exist_ok=True)

    sharp: dict[str, list[np.ndarray]] = {}
    blurred: dict[str, list[np.ndarray]] = {}
    for n, image in enumerate(images["image"], start=1):
        bgr = cv2.imread(str(c.image_path(image)))
        picture, scale = c.letterbox(bgr)
        rows = gt.iloc[by_image.get(image, np.array([], dtype=int))]
        gt_boxes = rows[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) * scale
        gt_cls = rows["cls"].to_numpy()
        valid = (round(bgr.shape[0] * scale), round(bgr.shape[1] * scale))
        points = c.background_points(gt_boxes, picture.shape[:2], valid, BACKGROUND_PER_IMAGE, rng)

        result = run_image(probe, picture, gt_boxes, gt_cls, points)
        result["cone_id"] = rows["cone"].to_numpy()
        result["bg_image"] = np.full(len(points), n - 1)
        for k, v in result.items():
            sharp.setdefault(k, []).append(v)

        if args.blur and n % BLUR_EVERY == 0 and len(rows):
            for length in BLUR_LENGTHS:
                p = cv2.filter2D(picture, -1, line_kernel(length)) if length else picture
                r = run_image(probe, p, gt_boxes, gt_cls, points[:0])
                r = {k: v for k, v in r.items() if not k.startswith("bg_")}
                r["cone_id"] = rows["cone"].to_numpy()
                r["length"] = np.full(len(rows), length)
                for k, v in r.items():
                    blurred.setdefault(k, []).append(v)
        if n % 100 == 0:
            print(f"{n}/{len(images)} images")

    np.savez(c.RUNS / "features.npz", **{k: np.concatenate(v) for k, v in sharp.items()})
    gt.to_csv(c.RUNS / "cones.csv", index=False)
    print(f"wrote {c.RUNS / 'features.npz'} and {c.RUNS / 'cones.csv'}")
    if args.blur:
        np.savez(c.RUNS / "blur.npz", **{k: np.concatenate(v) for k, v in blurred.items()})
        print(f"wrote {c.RUNS / 'blur.npz'}")


if __name__ == "__main__":
    main()
