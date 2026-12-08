"""Pull intermediate features out of the fine-tuned YOLO26s with forward hooks.

The model is run directly (not through `YOLO.predict`, which works on a private copy of the
network where hooks on our copy never fire). `letterbox` prepares an image the way
`YOLO.predict` does at imgsz 1280, so the recorded features belong to the same forward pass as
the Phase I detections; `test_features.py` checks that the boxes agree.

Layers in `LAYERS` (YOLO26s, input H x W, both multiples of 32):

| Name | Module | Output | What it is |
|---|---|---|---|
| `backbone_p3/p4/p5` | `model.4`, `model.6`, `model.10` | 256/256/512 ch at H/8, H/16, H/32 | Backbone stages before the FPN |
| `neck_p3/p4/p5` | `model.16`, `model.19`, `model.22` | 128/256/512 ch at H/8, H/16, H/32 | FPN outputs that feed the head |
| `cls_p3/p4/p5` | `model.23.cv3.{0,1,2}` | 5 ch, class logits per cell | Sigmoid gives the class scores the detector thresholds |
| `box_p3/p4/p5` | `model.23.cv2.{0,1,2}` | 4 ch, box distances per cell | Left, top, right, bottom in cells of that level |

YOLO26 has no separate objectness: a cell's confidence is its highest class score. Predict
runs the one-to-many branch (`cv2`/`cv3`) with NMS, so that is the branch hooked here.

Example:

    model = load_model()
    feats, preds, lb = extract(model, "data/fsoco5/test/images/amz_amz_00000.jpg")
    cones = lb.to_input(label_boxes_xyxy)  # original pixels to model-input pixels
    per_cone = pool_boxes(feats["neck_p3"], torch.from_numpy(cones), stride=8)  # (N, 128)

Run `uv run phase2/ai-aided/features.py IMAGE...` to print the layer shapes and detection count.
"""

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from torchvision.ops import roi_align
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

WEIGHTS = Path("runs/yolo26s-1280/weights/best.pt")
IMGSZ = 1280
STRIDES = {"p3": 8, "p4": 16, "p5": 32}
LAYERS = {
    "backbone_p3": "model.4",
    "backbone_p4": "model.6",
    "backbone_p5": "model.10",
    "neck_p3": "model.16",
    "neck_p4": "model.19",
    "neck_p5": "model.22",
    "cls_p3": "model.23.cv3.0",
    "cls_p4": "model.23.cv3.1",
    "cls_p5": "model.23.cv3.2",
    "box_p3": "model.23.cv2.0",
    "box_p4": "model.23.cv2.1",
    "box_p5": "model.23.cv2.2",
}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(weights: Path = WEIGHTS, device: str | None = None) -> nn.Module:
    """The detection network (an Ultralytics DetectionModel) in eval mode, in float32."""
    net = YOLO(weights).model
    assert isinstance(net, nn.Module)
    return net.float().eval().to(device or default_device())


@dataclass(frozen=True)
class Letterboxed:
    """An image resized and padded for the model, with the mapping back to the original."""

    tensor: torch.Tensor  # (1, 3, H, W), RGB, 0 to 1
    scale: tuple[float, float]  # (x, y) model-input pixels per original pixel
    pad: tuple[int, int]  # (left, top) padding in model-input pixels
    orig_shape: tuple[int, int]  # (height, width) of the original image

    def to_input(self, xyxy: np.ndarray) -> np.ndarray:
        """Boxes (N, 4) in original pixels to model-input pixels."""
        (sx, sy), (left, top) = self.scale, self.pad
        return xyxy * np.array([sx, sy, sx, sy]) + np.array([left, top, left, top])

    def to_original(self, xyxy: np.ndarray) -> np.ndarray:
        """Boxes (N, 4) in model-input pixels to original pixels."""
        (sx, sy), (left, top) = self.scale, self.pad
        return (xyxy - np.array([left, top, left, top])) / np.array([sx, sy, sx, sy])


def letterbox(image: str | Path | np.ndarray, imgsz: int = IMGSZ, stride: int = 32) -> Letterboxed:
    """Resize and pad like `YOLO.predict` on a single image (rect mode, centred padding).

    `image` is a path or a BGR uint8 array as OpenCV reads it.
    """
    if isinstance(image, np.ndarray):
        bgr = image
    else:
        read = cv2.imread(str(image))
        if read is None:
            raise FileNotFoundError(image)
        bgr = read
    height, width = bgr.shape[:2]
    padded = LetterBox(imgsz, auto=True, stride=stride)(image=bgr)
    assert isinstance(padded, np.ndarray)
    # LetterBox rounds each resized side and centres the image; Ultralytics' scale_boxes maps
    # boxes back with these per-axis gains and paddings.
    gain = min(imgsz / height, imgsz / width)
    new_w, new_h = max(round(width * gain), 1), max(round(height * gain), 1)
    pad = (round((padded.shape[1] - new_w) / 2 - 0.1), round((padded.shape[0] - new_h) / 2 - 0.1))
    rgb = np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb).float().div(255).unsqueeze(0)
    return Letterboxed(tensor, (new_w / width, new_h / height), pad, (height, width))


class FeatureRecorder:
    """Record the outputs of named submodules while the block runs; the hooks go on exit.

    `layers` maps a name of your choice to a submodule path (see `LAYERS`). Outputs are detached
    and kept on the model's device; after the block, `features[name]` holds the last one.
    """

    def __init__(self, model: nn.Module, layers: Mapping[str, str] = LAYERS) -> None:
        self.model = model
        self.layers = dict(layers)
        self.features: dict[str, torch.Tensor] = {}
        self._handles: list[RemovableHandle] = []

    def __enter__(self) -> Self:
        for name, path in self.layers.items():
            module = self.model.get_submodule(path)
            self._handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _hook(self, name: str):
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self.features[name] = output.detach()

        return hook


def extract(
    model: nn.Module,
    image: str | Path | np.ndarray,
    layers: Mapping[str, str] = LAYERS,
    imgsz: int = IMGSZ,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, Letterboxed]:
    """One forward pass. Returns the recorded features and the decoded predictions (on CPU).

    The predictions have shape (1, 4 + 5, cells): box centre x, y, width, height in model-input
    pixels, then the five class scores, for every cell of P3, P4 and P5 in that order.
    """
    lb = letterbox(image, imgsz)
    device = next(model.parameters()).device
    with FeatureRecorder(model, layers) as rec, torch.no_grad():
        out = model(lb.tensor.to(device))
    preds = out[0] if isinstance(out, (tuple, list)) else out
    feats = {name: f.cpu() for name, f in rec.features.items()}
    return feats, preds.cpu(), lb


def detect(preds: torch.Tensor, conf: float = 0.25, iou: float = 0.5) -> torch.Tensor:
    """NMS as `YOLO.predict` does it: (N, 6) rows of x0, y0, x1, y1, score, class (input px)."""
    return non_max_suppression(preds, conf, iou, max_det=300)[0]


def pool_boxes(feature: torch.Tensor, boxes: torch.Tensor, stride: int) -> torch.Tensor:
    """Average a feature map (1, C, h, w) under each box (N, 4, model-input xyxy): (N, C).

    Uses bilinear ROI align with one output cell, so a box smaller than a cell still gets the
    interpolated value at its position.
    """
    rois = torch.cat([torch.zeros(len(boxes), 1), boxes.float()], dim=1).to(feature)
    pooled = roi_align(feature, rois, output_size=1, spatial_scale=1 / stride, aligned=True)
    return pooled.flatten(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    model = load_model(args.weights, args.device)
    for image in args.images:
        feats, preds, lb = extract(model, image)
        print(f"{image.name}: original {lb.orig_shape}, input {tuple(lb.tensor.shape[2:])}")
        for name, f in feats.items():
            print(f"  {name:12s} {tuple(f.shape)}")
        print(f"  {len(detect(preds))} detections at confidence 0.25")


if __name__ == "__main__":
    main()
