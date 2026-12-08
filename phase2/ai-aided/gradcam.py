"""Grad-CAM for the cone detector: what does a cone's class score lean on?

Grad-CAM (Selvaraju et al., course lecture 5) weights the channels of a layer by the mean
gradient of one output and keeps the positive part of the weighted sum. For a detector the
output is the class logit of the P3 head cell that answers for a cone (the highest-scoring cell
under the box, for the labelled class). The layer is the P3 backbone stage (`backbone_p3`): the
gradient reaches it through the FPN, which brings in the context of P4 and P5, so the map can
show how much of the evidence lies outside the cone itself.

Measured per cone: the share of the map inside the box and in a ring of 32 model-input pixels
around it. Groups: detected and missed cones of 6 to 11 px and of 11 to 23 px (the sizes P3
answers for, see H1). Sanity check (Adebayo et al., 2018, mentioned in the course): the same
maps from a model whose P3 class head is re-initialised must differ from the trained ones.

    uv run phase2/ai-aided/gradcam.py

Writes `results/gradcam_*.csv`, `figures/gradcam_groups.{svg,png}` and
`figures/gradcam_examples.{svg,png}`.
"""

import copy
from pathlib import Path

import analysis
import cone_table
import features
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from torch import nn

sa = analysis.size_analysis
STRIDE = 8
RING = 32  # model-input pixels around the box
LAYER = "backbone_p3"
HEAD = "cls_p3"
GROUPS = [("detected", "small"), ("missed", "small"), ("detected", "medium"), ("missed", "medium")]
CAM_MAP = LinearSegmentedColormap.from_list(
    "cam", [(0.38, 0.31, 0.84, 0.0), (0.60, 0.20, 0.90, 0.6), (0.85, 0.15, 0.55, 0.95)]
)
GROUP_COLOURS = {"detected": sa.MUTED, "missed": sa.OUTCOME_COLOURS[3]}


def mass_shares(cam: np.ndarray, box: np.ndarray, ring: int) -> tuple[float, float]:
    """Share of the map's mass inside the box, and in the ring of `ring` px around it."""
    total = float(cam.sum())
    if total <= 0:
        return float("nan"), float("nan")
    h, w = cam.shape
    x0, y0, x1, y1 = (round(v) for v in box)
    inside = cam[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)].sum()
    outer = cam[max(y0 - ring, 0) : min(y1 + ring, h), max(x0 - ring, 0) : min(x1 + ring, w)].sum()
    return float(inside / total), float((outer - inside) / total)


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two maps of the same shape."""
    return float(spearmanr(a.ravel(), b.ravel()).statistic)


def sample_cones(boxes: pd.DataFrame, per_group: int, seed: int = 0) -> pd.DataFrame:
    """Up to `per_group` labelled cones for each outcome (detected, missed) and size group."""
    cones = boxes[(boxes["source"] == "cone") & (boxes["height_in"] < 23)].copy()
    cones["size"] = np.where(cones["height_in"] < analysis.SMALL, "small", "medium")
    cones = cones[cones["outcome"].isin(["detected", "missed"]) & (cones["cls"] < 4)]
    parts = [
        g.sample(min(per_group, len(g)), random_state=seed)
        for _, g in cones.groupby(["outcome", "size"])
    ]
    return pd.concat(parts).sort_values(["image", "box_id"]).reset_index(drop=True)


def target_cell(logits: torch.Tensor, box: np.ndarray, stride: int = STRIDE) -> tuple[int, int]:
    """The (row, col) of the highest logit among cells whose centre is in the box."""
    h, w = logits.shape
    x0, y0, x1, y1 = box
    cols = [c for c in range(w) if x0 <= (c + 0.5) * stride <= x1]
    rows = [r for r in range(h) if y0 <= (r + 0.5) * stride <= y1]
    if not cols or not rows:
        cols = [min(max(int((x0 + x1) / 2 // stride), 0), w - 1)]
        rows = [min(max(int((y0 + y1) / 2 // stride), 0), h - 1)]
    sub = logits[rows][:, cols]
    r, c = np.unravel_index(int(sub.argmax()), tuple(sub.shape))
    return rows[int(r)], cols[int(c)]


def cams(
    model: nn.Module,
    image: str | Path | np.ndarray,
    boxes: pd.DataFrame,
    classes: np.ndarray,
    mode: str = "pixel",
) -> tuple[list[np.ndarray], features.Letterboxed]:
    """Maps at the stride of `LAYER` for each box and its labelled class.

    `mode` "pooled" is Grad-CAM as published: channel weights are the gradient averaged over the
    whole map. `mode` "pixel" keeps the gradient of every position (gradient x activation, summed
    over channels), which stays local to the cell the logit comes from.
    """
    lb = features.letterbox(image)
    device = next(model.parameters()).device
    x = lb.tensor.to(device).requires_grad_(True)
    store: dict[str, torch.Tensor] = {}

    def keep(name: str):
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            store[name] = output

        return hook

    handles = [
        model.get_submodule(features.LAYERS[LAYER]).register_forward_hook(keep("act")),
        model.get_submodule(features.LAYERS[HEAD]).register_forward_hook(keep("cls")),
    ]
    try:
        with torch.enable_grad():
            model(x)
            act, cls = store["act"], store["cls"]
            rois = lb.to_input(boxes[["x0", "y0", "x1", "y1"]].to_numpy(dtype=float))
            maps = []
            for box, c in zip(rois, classes, strict=True):
                row, col = target_cell(cls[0, int(c)].detach().cpu(), box)
                (grad,) = torch.autograd.grad(cls[0, int(c), row, col], act, retain_graph=True)
                weights = grad.mean(dim=(2, 3), keepdim=True) if mode == "pooled" else grad
                cam = torch.relu((weights * act.detach()).sum(dim=1))[0]
                maps.append(cam.cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    return maps, lb


def randomised_head(model: nn.Module) -> nn.Module:
    """A copy of the model whose P3 class head has new random weights (sanity check)."""
    clone = copy.deepcopy(model)
    torch.manual_seed(0)  # the same random head on every run
    for module in clone.get_submodule(features.LAYERS[HEAD]).modules():
        if isinstance(module, nn.Conv2d):
            module.reset_parameters()
    return clone


def upsample(cam: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a stride-8 map to the model input size (h, w)."""
    up = F.interpolate(torch.from_numpy(cam)[None, None], size=shape, mode="bilinear")
    return up[0, 0].numpy()


def run(
    model: nn.Module, sample: pd.DataFrame, images_dir: Path, mode: str, sanity_every: int = 4
) -> tuple[pd.DataFrame, list[dict]]:
    """Maps for the sampled cones: mass shares, sanity correlations and example crops."""
    random_model = randomised_head(model)
    rows, examples = [], []
    for n, (image, group) in enumerate(sample.groupby("image")):
        path = next(images_dir.glob(f"{image}.*"))
        classes = group["cls"].to_numpy()
        maps, lb = cams(model, path, group, classes, mode)
        check = n % sanity_every == 0
        random_maps = cams(random_model, path, group, classes, mode)[0] if check else None
        rois = lb.to_input(group[["x0", "y0", "x1", "y1"]].to_numpy(dtype=float))
        shape = (lb.tensor.shape[2], lb.tensor.shape[3])
        for i, (cone, cam, box) in enumerate(
            zip(group.to_dict("records"), maps, rois, strict=True)
        ):
            up = upsample(cam, shape)
            inside, ring = mass_shares(up, box, RING)
            window = sum(mass_shares(up, box, 128))
            corr = rank_correlation(cam, random_maps[i]) if random_maps is not None else np.nan
            rows.append(
                {
                    "box_id": cone["box_id"],
                    "image": image,
                    "team": cone["team"],
                    "outcome": cone["outcome"],
                    "size": cone["size"],
                    "height_in": cone["height_in"],
                    "inside": inside,
                    "ring": ring,
                    "within_128px": window,
                    "mode": mode,
                    "random_head_corr": corr,
                }
            )
            examples.append({"box_id": cone["box_id"], "outcome": cone["outcome"], "size": cone["size"], "box": box, "cam": up, "image": lb.tensor[0].permute(1, 2, 0).numpy()})  # fmt: skip
        if len(examples) > 60:  # keep only a few crops in memory: reduce to small ones
            examples = [e for e in examples if e["size"] == "small"][-40:]
    return pd.DataFrame(rows), examples


def crop(example: dict, context: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Image and map around the cone, `context` px beyond the box (model-input pixels)."""
    x0, y0, x1, y1 = example["box"]
    h, w = example["cam"].shape
    xs = slice(max(int(x0) - context, 0), min(int(x1) + context, w))
    ys = slice(max(int(y0) - context, 0), min(int(y1) + context, h))
    return example["image"][ys, xs], example["cam"][ys, xs] / max(example["cam"].max(), 1e-9)


def plot_groups(table: pd.DataFrame, ax_left, ax_right) -> None:
    for ax, col, label in (
        (ax_left, "inside", "Share of the map inside the cone"),
        (ax_right, "ring", "Share in the 32 px around it"),
    ):
        for i, (outcome, size) in enumerate(GROUPS):
            v = (
                table[(table["outcome"] == outcome) & (table["size"] == size)][col]
                .dropna()
                .to_numpy()
            )
            lo, hi = analysis.bootstrap_ci(v)
            x = i + (0.0 if size == "small" else 0.3)
            ax.bar(i, v.mean(), width=0.66, color=GROUP_COLOURS[outcome], edgecolor=sa.SURFACE, linewidth=2, zorder=3)  # fmt: skip
            ax.plot([i, i], [lo, hi], color=sa.INK, lw=1.6, zorder=4)
            ax.text(i, hi + 0.012, f"{v.mean():.2f}", ha="center", fontsize=10, color=sa.INK_2)
            del x
        ax.set_xticks(range(len(GROUPS)), [f"{o}\n{'< 11' if s == 'small' else '11–23'} px" for o, s in GROUPS], fontsize=10)  # fmt: skip
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)


def plot_examples(examples: list[dict], fig: plt.Figure, per_row: int = 5) -> None:
    small = [e for e in examples if e["size"] == "small"]
    axes = fig.subplots(2, per_row)
    for r, outcome in enumerate(("detected", "missed")):
        chosen = [e for e in small if e["outcome"] == outcome][:per_row]
        for c in range(per_row):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(chosen):
                continue
            img, cam = crop(chosen[c])
            ax.imshow(img, interpolation="nearest")
            ax.imshow(cam**0.7, cmap=CAM_MAP, vmin=0, vmax=1, interpolation="bilinear")
            x0, y0, x1, y1 = chosen[c]["box"]
            cx, cy = img.shape[1] / 2, img.shape[0] / 2
            ax.add_patch(plt.Rectangle((cx - (x1 - x0) / 2, cy - (y1 - y0) / 2), x1 - x0, y1 - y0, fill=False, ec=GROUP_COLOURS[outcome], lw=1.5))  # fmt: skip
        axes[r, 0].set_title(outcome, loc="left", fontsize=11, color=sa.INK_2)


def main() -> None:
    boxes, _feats = cone_table.load()
    sample = sample_cones(boxes, per_group=80)
    print(f"{len(sample)} cones in {sample['image'].nunique()} images")
    model = features.load_model()
    images_dir = Path("data/fsoco5/test/images")
    tables, examples = [], []
    for mode in ("pooled", "pixel"):
        table, ex = run(model, sample, images_dir, mode)
        tables.append(table)
        if mode == "pixel":
            examples = ex
    all_tables = pd.concat(tables, ignore_index=True)
    analysis.RESULTS.mkdir(parents=True, exist_ok=True)
    all_tables.to_csv(analysis.RESULTS / "gradcam_cones.csv", index=False)
    summary = (
        all_tables.groupby(["mode", "outcome", "size"])
        .agg(n=("inside", "size"), inside=("inside", "mean"), ring=("ring", "mean"), within_128px=("within_128px", "mean"), random_head_corr=("random_head_corr", "mean"))
        .reset_index()
    )  # fmt: skip
    summary.to_csv(analysis.RESULTS / "gradcam_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    table = tables[1]

    sa.style()
    fig, (a, b) = plt.subplots(1, 2, figsize=sa.FIGSIZE, constrained_layout=True)
    plot_groups(table, a, b)
    analysis.save_figure(fig, "gradcam_groups")
    plt.close(fig)
    fig = plt.figure(figsize=sa.FIGSIZE, constrained_layout=True)
    plot_examples(examples, fig)
    analysis.save_figure(fig, "gradcam_examples")
    plt.close(fig)


if __name__ == "__main__":
    main()
