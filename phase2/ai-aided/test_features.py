"""Tests for features.py. The model tests need the trained weights and the test split.

Run from the repository root with `uv run pytest`. Without `runs/yolo26s-1280/weights/best.pt`
or `data/fsoco5/test/images`, the model tests are skipped and only the unit tests run.
"""

from pathlib import Path

import features
import numpy as np
import pytest
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO
from ultralytics.engine.results import Results

WEIGHTS = Path("runs/yolo26s-1280/weights/best.pt")
TEST_IMAGES = Path("data/fsoco5/test/images")
# The first image of each test team: four cameras and image sizes.
IMAGES = [
    "amz_amz_00000.jpg",
    "aristurtle_amz_00828.png",
    "eufs_eufs_00000.png",
    "penn_amz_00809.png",
]

needs_model = pytest.mark.skipif(
    not WEIGHTS.exists() or not TEST_IMAGES.exists(),
    reason="needs the trained weights and data/fsoco5 (see README)",
)


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    return features.load_model(WEIGHTS, device="cpu")


@pytest.fixture(scope="module", params=IMAGES)
def image(request: pytest.FixtureRequest) -> Path:
    return TEST_IMAGES / request.param


# Unit tests: no model needed.


def test_to_input_maps_original_corners_to_the_padded_input() -> None:
    lb = features.letterbox(np.zeros((600, 1000, 3), dtype=np.uint8), imgsz=1280)
    # 1000 -> 1280 is a scale of 1.28; 600 * 1.28 = 768, already a multiple of 32: no padding.
    assert lb.tensor.shape == (1, 3, 768, 1280)
    assert lb.scale == pytest.approx((1.28, 1.28))
    corners = lb.to_input(np.array([[0.0, 0.0, 1000.0, 600.0]]))
    np.testing.assert_allclose(corners, [[0.0, 0.0, 1280.0, 768.0]], atol=1e-6)


def test_letterbox_pads_the_short_side_to_a_stride_multiple() -> None:
    # 710 * 1.28 = 909 rows, padded to 928 (the next multiple of 32): 9 rows on top, 10 below.
    lb = features.letterbox(np.zeros((710, 1000, 3), dtype=np.uint8), imgsz=1280)
    assert lb.tensor.shape == (1, 3, 928, 1280)
    assert lb.pad == (0, 9)
    # Each side is scaled by its own rounded length: 909 / 710 rows, 1280 / 1000 columns.
    assert lb.scale == pytest.approx((1.28, 909 / 710))
    origin = lb.to_input(np.array([[0.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(origin, [[0.0, 9.0, 0.0, 9.0]], atol=1e-6)
    np.testing.assert_allclose(lb.to_original(origin), [[0.0, 0.0, 0.0, 0.0]], atol=1e-6)


def test_pool_boxes_averages_the_cells_under_each_box() -> None:
    # One channel whose value is the column index: a box over columns 2-3 averages to 2.5.
    fmap = torch.arange(8.0).repeat(8, 1)[None, None]  # (1, 1, 8, 8)
    stride = 8
    boxes = torch.tensor([[2 * stride, 0.0, 4 * stride, 8 * stride]])
    pooled = features.pool_boxes(fmap, boxes, stride)
    assert pooled.shape == (1, 1)
    assert pooled.item() == pytest.approx(2.5, abs=0.05)


def test_pool_boxes_gives_one_row_per_box() -> None:
    fmap = torch.randn(1, 16, 10, 10)
    boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0], [10.0, 10.0, 40.0, 60.0], [1.0, 2.0, 3.0, 4.0]])
    assert features.pool_boxes(fmap, boxes, stride=8).shape == (3, 16)


# Model tests: real weights on real test images.


@needs_model
def test_recorder_captures_each_fpn_level_at_its_stride(
    model: torch.nn.Module, image: Path
) -> None:
    feats, _, lb = features.extract(model, image)
    _, _, h, w = lb.tensor.shape
    for level, stride, channels in (("p3", 8, 128), ("p4", 16, 256), ("p5", 32, 512)):
        assert feats[f"neck_{level}"].shape == (1, channels, h // stride, w // stride)
        assert feats[f"cls_{level}"].shape == (1, 5, h // stride, w // stride)
        assert feats[f"box_{level}"].shape == (1, 4, h // stride, w // stride)


@needs_model
def test_recorder_removes_its_hooks_on_exit(model: torch.nn.Module) -> None:
    lb = features.letterbox(TEST_IMAGES / IMAGES[0])
    with features.FeatureRecorder(model, features.LAYERS) as rec, torch.no_grad():
        model(lb.tensor)
    assert set(rec.features) == set(features.LAYERS)
    for path in features.LAYERS.values():
        assert not model.get_submodule(path)._forward_hooks


@needs_model
def test_class_maps_are_the_scores_the_detector_uses(model: torch.nn.Module, image: Path) -> None:
    feats, preds, _ = features.extract(model, image)
    maps = torch.cat([feats[f"cls_{lv}"].flatten(2) for lv in ("p3", "p4", "p5")], dim=2)
    torch.testing.assert_close(maps.sigmoid(), preds[:, 4:, :], atol=1e-5, rtol=1e-4)


@needs_model
def test_detections_match_ultralytics_predict(model: torch.nn.Module, image: Path) -> None:
    _, preds, lb = features.extract(model, image)
    ours = lb.to_original(features.detect(preds, conf=0.25)[:, :4].numpy())
    ref = YOLO(WEIGHTS).predict(str(image), imgsz=1280, conf=0.25, device="cpu", verbose=False)
    result = next(iter(ref))
    assert isinstance(result, Results) and result.boxes is not None
    theirs = torch.as_tensor(result.boxes.xyxy).cpu()
    assert len(ours) == len(theirs) > 0
    iou = box_iou(torch.from_numpy(ours).float(), theirs)
    assert (iou.max(dim=1).values > 0.999).all()
