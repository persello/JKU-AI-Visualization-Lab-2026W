"""Shared helpers for the Phase II analyses: per-box features from one forward pass.

`pool_image` runs the fine-tuned detector once on an image and, for every box given (labelled
cones or detections, in original pixels), returns

- the feature vector pooled under the box at the layers in `POOLED` (ROI align, see
  `features.pool_boxes`), and
- the peak class score under the box at each FPN level (`peak_p3/p4/p5`, shape (N, 5)): the
  highest sigmoid score among the cells whose centre lies in the box.

`motion_kernel` and `blur` smear an image along a line (as Phase I did), and `linear_cka`
compares two feature sets of the same samples.
"""

from pathlib import Path

import cv2
import features
import numpy as np
import pandas as pd
import torch
from torch import nn

# Layers pooled under every box, with the stride of their map.
POOLED = {
    "backbone_p3": 8,
    "backbone_p4": 16,
    "backbone_p5": 32,
    "neck_p3": 8,
    "neck_p4": 16,
    "neck_p5": 32,
}
PEAKS = {"peak_p3": ("cls_p3", 8), "peak_p4": ("cls_p4", 16), "peak_p5": ("cls_p5", 32)}


def peak_scores(cls_logits: torch.Tensor, boxes: torch.Tensor, stride: int) -> torch.Tensor:
    """Highest class score (N, 5) among the cells whose centre is inside each box.

    `cls_logits` is (1, 5, h, w); `boxes` (N, 4) xyxy in model-input pixels. A box with no cell
    centre inside takes the cell under its own centre, so small boxes still get a value.
    """
    scores = torch.sigmoid(cls_logits[0])  # (5, h, w)
    _, h, w = scores.shape
    centres_x = (torch.arange(w) + 0.5) * stride
    centres_y = (torch.arange(h) + 0.5) * stride
    out = torch.zeros(len(boxes), scores.shape[0])
    for i, (x0, y0, x1, y1) in enumerate(boxes.tolist()):
        cols = torch.nonzero((centres_x >= x0) & (centres_x <= x1)).flatten()
        rows = torch.nonzero((centres_y >= y0) & (centres_y <= y1)).flatten()
        if len(cols) == 0 or len(rows) == 0:
            cols = torch.tensor([min(max(int((x0 + x1) / 2 // stride), 0), w - 1)])
            rows = torch.tensor([min(max(int((y0 + y1) / 2 // stride), 0), h - 1)])
        out[i] = scores[:, rows[:, None], cols[None, :]].flatten(1).amax(dim=1)
    return out


def pool_features(
    feats: dict[str, torch.Tensor], lb: features.Letterboxed, boxes: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Pooled features and peak scores for `boxes` (x0..y1, pixels of the image `lb` came from)."""
    xyxy = lb.to_input(boxes[["x0", "y0", "x1", "y1"]].to_numpy(dtype=float))
    rois = torch.from_numpy(xyxy)
    out: dict[str, np.ndarray] = {}
    for name, stride in POOLED.items():
        out[name] = features.pool_boxes(feats[name], rois, stride).numpy()
    for name, (layer, stride) in PEAKS.items():
        out[name] = peak_scores(feats[layer], rois.float(), stride).numpy()
    return out


def pool_image(
    model: nn.Module, image: str | Path | np.ndarray, boxes: pd.DataFrame
) -> dict[str, np.ndarray]:
    """One forward pass; per-box pooled features and peak scores for `boxes` (original px)."""
    feats, _preds, lb = features.extract(model, image)
    return pool_features(feats, lb, boxes)


def motion_kernel(length: int, direction: str) -> np.ndarray:
    """A normalised line kernel: (1, length) for 'horizontal', (length, 1) for 'vertical'."""
    line = np.full(length, 1.0 / length, dtype=np.float32)
    return line[None, :] if direction == "horizontal" else line[:, None]


def blur(image: np.ndarray, length: int, direction: str) -> np.ndarray:
    """Smear a BGR image along a line of `length` pixels (1 leaves it unchanged)."""
    if length <= 1:
        return image
    return cv2.filter2D(image, -1, motion_kernel(length, direction), borderType=cv2.BORDER_REFLECT)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two feature sets of the same N samples: (N, p) and (N, q)."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    cross = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(cross / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))
