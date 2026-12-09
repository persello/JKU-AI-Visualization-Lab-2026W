# Phase II: what did the model learn?, ai-aided pair

Pair: Riccardo Persello, Mark Berecz

Generative AI is part of the process. Record the important interactions in `ai-interactions/phase2/`.

Results, figures and limits: [`FINDINGS.md`](FINDINGS.md). The interactive view: open [`explorer.html`](explorer.html) in a browser.

## Files and run order

Run from the repository root. Each script needs the weights, `data/fsoco5` and Phase I's `runs/phase1/test/predictions.csv`; the cache in `runs/phase2/` is not in git.

| Script | What it does | Writes |
|---|---|---|
| `features.py` | Hooks for backbone, neck and head outputs (below) | |
| `cone_pass.py` | Shared helpers: head peaks per level, ROI pooling, blur, linear CKA | |
| `cone_table.py` | One row per box (19,089 cones, 3,980 false boxes, 5,772 background) with pooled features; `--force` rebuilds | `runs/phase2/boxes.csv`, `features.npz` |
| `analysis.py` | Shared helpers: size groups, cross-validated probes, bootstrap, figure saving | |
| `h1_size.py` | H1: score per FPN level against size; probes; small-cone precision and recall | `h1_*` |
| `h2_camera.py` | H2: team probe at equal size, centroid distances, nearest neighbours | `h2_*` |
| `h3_blur.py` | H3: cosine and CKA to the sharp image per layer under blur; streak false boxes | `h3_*` |
| `gradcam.py` | Grad-CAM (pixel-wise, and pooled as the failed variant) with a randomised-head check | `gradcam_*` |
| `explorer.py` | Builds the self-contained interactive view from `explorer_template.html` | `explorer.html` |

Outputs go to `figures/` (SVG and PNG) and `results/` (CSV). `cone_table.py` goes first; the rest only need its cache and can run in any order. Every script has tests (`test_*.py`).

## Reading features out of the model

`features.py` runs the fine-tuned YOLO26s on one image and records the outputs of chosen layers with forward hooks: the backbone and FPN levels P3, P4 and P5, and the head's per-level class logits and box distances. Its docstring lists the layers and their shapes. It prepares the image as `YOLO.predict` does at imgsz 1280, so the features come from the same forward pass as the Phase I detections.

```python
import torch
from features import extract, load_model, pool_boxes

model = load_model()  # runs/yolo26s-1280/weights/best.pt, on MPS or CUDA when there is one
feats, preds, lb = extract(model, "data/fsoco5/test/images/amz_amz_00000.jpg")
boxes = torch.from_numpy(lb.to_input(label_boxes_xyxy))  # original pixels to model-input pixels
per_cone = pool_boxes(feats["neck_p3"], boxes, stride=8)  # (cones, 128)
```

Run scripts in this folder from the repository root, for example `uv run phase2/ai-aided/features.py data/fsoco5/test/images/amz_amz_00000.jpg`, which prints the layer shapes and the number of detections. One image takes about 0.1 s on an Apple-silicon GPU.

## Tests

```bash
uv run pytest
```

The tests check, on one image of each test team, that the recorded class maps are the scores the detector uses, and that the boxes match `YOLO.predict`. They need the weights and `data/fsoco5`; without them only the unit tests run.
