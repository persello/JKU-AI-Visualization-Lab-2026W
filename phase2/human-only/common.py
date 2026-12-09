"""Shared helpers for the Phase II scripts: the test cones with their Phase I outcome, and the model.

The Phase I outcome of every labelled cone (detected, box off, wrong class, missed) comes from
`phase1/human-only/size_analysis.py`, run on the predictions of `phase1/human-only/predict_test.py`.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase1" / "human-only"))
import size_analysis as sa

WEIGHTS = ROOT / "models" / "yolo26s-fsoco5.pt"
DATA = ROOT / "data" / "fsoco5" / "test"
PREDICTIONS = ROOT / "runs" / "phase1" / "test"
RUNS = ROOT / "runs" / "phase2"
OUT = Path(__file__).resolve().parent

# Layers whose output we read: backbone stages and the three neck outputs the head uses.
LAYERS = {
    2: "backbone s4",
    4: "backbone s8",
    6: "backbone s16",
    8: "backbone s32",
    10: "backbone s32 + attention",
    16: "neck P3 (s8)",
    19: "neck P4 (s16)",
    22: "neck P5 (s32)",
}
STRIDES = {2: 4, 4: 8, 6: 16, 8: 32, 10: 32, 16: 8, 19: 16, 22: 32}
HEAD_LEVELS = [16, 19, 22]

# The three size groups of Phase I, in model-input pixels.
GROUPS = [("small, < 11 px", 0, 11), ("medium, 11–32 px", 11, 32), ("large, ≥ 32 px", 32, np.inf)]
GROUP_NAMES = [g[0] for g in GROUPS]
GROUP_COLOURS = ["#b4b3ad", "#6f6e69", "#0b0b0b"]  # ordinal, as in Phase I: lighter is smaller
DETECTED, MISSED = "#1baf7a", "#e34948"  # outcome colours of Phase I
BACKGROUND = "#6250d6"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def group_of(height: np.ndarray) -> np.ndarray:
    out = np.full(len(height), "", dtype=object)
    for name, lo, hi in GROUPS:
        out[(height >= lo) & (height < hi)] = name
    return out


def load_cones() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every labelled test cone with its size, size group and Phase I outcome; and the images."""
    images = sa.load_images(PREDICTIONS / "images.csv")
    gt = sa.add_size(sa.load_ground_truth(DATA / "labels", images), images)
    pred = sa.add_size(pd.read_csv(PREDICTIONS / "predictions.csv"), images)
    sa.match(gt, pred)
    gt["group"] = group_of(gt["height_in"].to_numpy())
    gt["found"] = gt["outcome"] == "detected"
    gt = gt.reset_index(drop=True)
    gt.insert(0, "cone", np.arange(len(gt)))
    return gt, images


def load_model() -> torch.nn.Module:
    model = YOLO(str(WEIGHTS)).model
    assert isinstance(model, torch.nn.Module)
    model = model.to(device()).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def image_path(image: str) -> Path:
    return next((DATA / "images").glob(f"{image}.*"))


def letterbox(bgr: np.ndarray, imgsz: int = sa.IMGSZ) -> tuple[np.ndarray, float]:
    """Resize the long side to imgsz and pad right and bottom to a multiple of 32 (grey 114).

    The model then sees the cone at (x * scale, y * scale): no offset, unlike centred padding.
    """
    h, w = bgr.shape[:2]
    scale = imgsz / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ph, pw = -nh % 32, -nw % 32
    padded = cv2.copyMakeBorder(resized, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).float().div(255).unsqueeze(0).to(device())


class Probe:
    """Runs the model and keeps the outputs of the chosen layers."""

    def __init__(self, model: torch.nn.Module, layers: list[int]):
        self.model = model
        self.outputs: dict[int, torch.Tensor] = {}
        self.handles = [
            model.model[i].register_forward_hook(self._keep(i))  # type: ignore[index]
            for i in layers
        ]

    def _keep(self, i: int):
        def hook(_module, _inputs, output):
            self.outputs[i] = output

        return hook

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoded boxes (N x 4, xyxy in input pixels) and class logits (N x 5), for one image."""
        y, raw = self.model(x)
        xywh = y[0, :4].T
        boxes = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dim=1)
        logits = raw["one2many"]["scores"][0].T
        return boxes, logits

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU of every box in a (N x 4) with every box in b (M x 4), xyxy."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(dim=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(dim=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def target_anchors(
    boxes: torch.Tensor, logits: torch.Tensor, gt_boxes: torch.Tensor, gt_cls: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For every labelled cone, the anchor that comes closest to finding it.

    That is the anchor with the highest score for the cone's class among those whose box overlaps
    the cone with IoU >= 0.5; if no box overlaps that much, the anchor whose box overlaps most.
    Returns the anchor index, its score for the cone's class, and its IoU with the cone.
    """
    iou = box_iou(gt_boxes, boxes)  # cones x anchors
    score = torch.sigmoid(logits[:, gt_cls].T)  # cones x anchors
    good = iou >= 0.5
    best_good = torch.where(good, score, torch.full_like(score, -1)).argmax(dim=1)
    best_iou = iou.argmax(dim=1)
    anchor = torch.where(good.any(dim=1), best_good, best_iou)
    rows = torch.arange(len(gt_boxes), device=boxes.device)
    return anchor, score[rows, anchor], iou[rows, anchor]


def anchor_level(anchor: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Which head level (stride 8, 16 or 32) an anchor index belongs to."""
    h, w = shape
    n8, n16 = (h // 8) * (w // 8), (h // 16) * (w // 16)
    return np.select([anchor < n8, anchor < n8 + n16], [8, 16], 32)


def sample_at(feature: torch.Tensor, xy: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Bilinear sample of a feature map (1 x C x h x w) at points xy (N x 2, input pixels)."""
    h, w = shape
    grid = torch.stack([xy[:, 0] / w * 2 - 1, xy[:, 1] / h * 2 - 1], dim=1)
    out = torch.nn.functional.grid_sample(
        feature.float(), grid[None, None], mode="bilinear", align_corners=False
    )
    return out[0, :, 0].T  # N x C


def background_points(
    gt_boxes: np.ndarray, shape: tuple[int, int], valid: tuple[int, int], n: int, rng
) -> np.ndarray:
    """n random points inside the image (not the padding) at least 24 px away from every cone."""
    h, w = valid
    points = []
    for _ in range(n * 30):
        if len(points) == n:
            break
        x, y = rng.uniform(8, w - 8), rng.uniform(8, h - 8)
        if len(gt_boxes):
            dx = np.maximum(np.maximum(gt_boxes[:, 0] - x, x - gt_boxes[:, 2]), 0)
            dy = np.maximum(np.maximum(gt_boxes[:, 1] - y, y - gt_boxes[:, 3]), 0)
            if np.hypot(dx, dy).min() < 24:
                continue
        points.append((x, y))
    return np.array(points, dtype=np.float32).reshape(-1, 2)
