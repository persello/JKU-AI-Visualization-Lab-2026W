"""What do the model's features say about small, missed and blurred cones?

Reads runs/phase2/features.npz and blur.npz (from extract_features.py) and
- trains, per layer, a linear probe that tells a cone's centre from a background point, and one
  that tells blue from yellow cones; trained on half the images, scored on the other half;
- finds each cone's 10 nearest neighbours in the neck features among the cones and background
  points of other images, and counts how many of them are background;
- projects the P3 features to 2D (PCA fitted on cones and background);
- follows the features of the same cones under motion blur.

Writes tables to results/ and figures to figures/.
"""

import common as c
import numpy as np
import pandas as pd
import torch

K = 10
PROBE_STEPS = 300


def standardise(train: torch.Tensor, *others: torch.Tensor) -> list[torch.Tensor]:
    mean, std = train.mean(0), train.std(0) + 1e-6
    return [(t - mean) / std for t in (train, *others)]


def fit_probe(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-regularised logistic regression, full-batch L-BFGS."""
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    pos = y.float().mean()
    weight = torch.where(y, 0.5 / pos, 0.5 / (1 - pos))  # balance the two classes
    opt = torch.optim.LBFGS([w, b], max_iter=PROBE_STEPS, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = x @ w + b
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(z, y.float(), weight=weight)
            + 1e-3 * (w * w).sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a random positive scores above a negative."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    dev = c.device()
    f = np.load(c.RUNS / "features.npz")
    cones = pd.read_csv(c.RUNS / "cones.csv").set_index("cone").loc[f["cone_id"]].reset_index()
    cones["score"] = f["score"]
    cones["level"] = f["level"]
    images_csv = pd.read_csv(c.PREDICTIONS / "images.csv")
    all_images = list(images_csv["image"])
    cone_img = cones["image"].map({im: i for i, im in enumerate(all_images)}).to_numpy()
    bg_img = f["bg_image"]
    # Half the images train the probes, the other half test them.
    train_img = np.random.default_rng(0).random(len(all_images)) < 0.5
    groups = cones["group"].to_numpy()
    found = cones["found"].to_numpy()
    results = c.OUT / "results"
    results.mkdir(exist_ok=True)

    # 1. Linear probes per layer -------------------------------------------------------------
    probe_rows, coneness = [], {}
    for layer, name in c.LAYERS.items():
        xc = torch.from_numpy(f[f"cone_{layer}"]).float().to(dev)
        xb = torch.from_numpy(f[f"bg_{layer}"]).float().to(dev)
        tr_c, tr_b = train_img[cone_img], train_img[bg_img]
        x_train = torch.cat([xc[tr_c], xb[tr_b]])
        y_train = torch.cat(
            [
                torch.ones(int(tr_c.sum()), dtype=torch.bool),
                torch.zeros(int(tr_b.sum()), dtype=torch.bool),
            ]
        ).to(dev)
        x_train, xc_s, xb_s = standardise(x_train, xc, xb)
        w, b = fit_probe(x_train, y_train)
        sc = (xc_s @ w + b).cpu().numpy()
        sb = (xb_s @ w + b).cpu().numpy()
        coneness[layer] = (sc, sb, (w, b))
        test_b = sb[~tr_b]
        for g in c.GROUP_NAMES:
            for fnd in (True, False):
                keep = ~tr_c & (groups == g) & (found == fnd)
                s = sc[keep]
                probe_rows.append(
                    {
                        "layer": layer,
                        "name": name,
                        "stride": c.STRIDES[layer],
                        "group": g,
                        "found": fnd,
                        "n": int(keep.sum()),
                        "auc": auc(
                            np.concatenate([s, test_b]),
                            np.r_[np.ones(len(s), bool), np.zeros(len(test_b), bool)],
                        ),
                    }
                )
        # Colour probe: blue (0) against yellow (1), cones only.
        by = np.isin(cones["cls"].to_numpy(), [0, 1])
        tr = by & tr_c
        te = by & ~tr_c
        x_tr, x_te = standardise(xc[tr], xc[te])
        yc = torch.from_numpy(cones["cls"].to_numpy()[tr] == 0).to(dev)
        w2, b2 = fit_probe(x_tr, yc)
        pred = ((x_te @ w2 + b2) > 0).cpu().numpy()
        truth = cones["cls"].to_numpy()[te] == 0
        for g in c.GROUP_NAMES:
            m = groups[te] == g
            probe_rows.append(
                {
                    "layer": layer,
                    "name": name,
                    "stride": c.STRIDES[layer],
                    "group": g,
                    "found": "colour",
                    "n": int(m.sum()),
                    "auc": float((pred[m] == truth[m]).mean()),
                }
            )
        print(f"probes done for layer {layer} ({name})")
    probes = pd.DataFrame(probe_rows)
    probes.to_csv(results / "probes.csv", index=False, float_format="%.4f")

    # 2. Nearest neighbours in the neck features -----------------------------------------------
    knn_rows = []
    for layer in c.HEAD_LEVELS:
        xc = torch.from_numpy(f[f"cone_{layer}"]).float().to(dev)
        xb = torch.from_numpy(f[f"bg_{layer}"]).float().to(dev)
        x = torch.nn.functional.normalize(standardise(torch.cat([xc, xb]))[0], dim=1)
        img = torch.from_numpy(np.concatenate([cone_img, bg_img])).to(dev)
        is_bg = torch.cat(
            [torch.zeros(len(xc), dtype=torch.bool), torch.ones(len(xb), dtype=torch.bool)]
        ).to(dev)
        share = []
        for start in range(0, len(xc), 2048):
            end = min(start + 2048, len(xc))
            sim = x[start:end] @ x.T
            # Neighbours come from other images only: frames of one image are too alike.
            sim[img[start:end, None] == img[None, :]] = -2
            nn = sim.topk(K, dim=1).indices
            share.append(is_bg[nn].float().mean(1).cpu().numpy())
        cones[f"bg_neighbours_{layer}"] = np.concatenate(share)
        for b, rows in cones.groupby("bin"):
            for fnd, r in rows.groupby("found"):
                knn_rows.append(
                    {
                        "layer": layer,
                        "bin": int(b),
                        "found": fnd,
                        "n": len(r),
                        "height": r["height_in"].median(),
                        "bg_share": r[f"bg_neighbours_{layer}"].mean(),
                    }
                )
    knn = pd.DataFrame(knn_rows)
    knn.to_csv(results / "neighbours.csv", index=False, float_format="%.4f")

    # 3. PCA of the P3 features ----------------------------------------------------------------
    xc = torch.from_numpy(f["cone_16"]).float()
    xb = torch.from_numpy(f["bg_16"]).float()
    xs = standardise(torch.cat([xc, xb]))[0]
    _, s, v = torch.pca_lowrank(xs, q=2, center=True)
    proj = (xs - xs.mean(0)) @ v[:, :2]
    cones["pc1"], cones["pc2"] = proj[: len(xc), 0].numpy(), proj[: len(xc), 1].numpy()
    bg = pd.DataFrame({"pc1": proj[len(xc) :, 0].numpy(), "pc2": proj[len(xc) :, 1].numpy()})
    var = (s**2 / (xs - xs.mean(0)).pow(2).sum()).numpy()
    for layer in c.LAYERS:
        cones[f"coneness_{layer}"] = coneness[layer][0]
    cones.drop(columns=["x0", "y0", "x1", "y1"]).to_csv(
        results / "cones_phase2.csv", index=False, float_format="%.4f"
    )
    bg.to_csv(c.RUNS / "pca_background.csv", index=False)
    # The P3 probe's output on the background points of the test half, for the histogram.
    np.save(c.RUNS / "bg_coneness.npy", coneness[16][1][~train_img[bg_img]])

    # 4. Blur ----------------------------------------------------------------------------------
    blur = np.load(c.RUNS / "blur.npz")
    bl = pd.DataFrame({"cone": blur["cone_id"], "length": blur["length"], "score": blur["score"]})
    info = cones.set_index("cone")
    bl["group"] = info.loc[bl["cone"], "group"].to_numpy()
    bl["found"] = info.loc[bl["cone"], "found"].to_numpy()
    sharp_mask = bl["length"].to_numpy() == 0
    order = {cid: i for i, cid in enumerate(bl.loc[sharp_mask, "cone"])}
    ref = np.array([order[cid] for cid in bl["cone"]])
    for layer in c.LAYERS:
        x = torch.from_numpy(blur[f"cone_{layer}"]).float()
        x0 = x[sharp_mask][ref]
        bl[f"cos_{layer}"] = torch.nn.functional.cosine_similarity(x, x0, dim=1).numpy()
        w, b = coneness[layer][2]
        # Standardise with the statistics the probe was trained with.
        train_c = train_img[cone_img]
        xt = torch.cat(
            [
                torch.from_numpy(f[f"cone_{layer}"]).float()[train_c],
                torch.from_numpy(f[f"bg_{layer}"]).float()[train_img[bg_img]],
            ]
        )
        mean, std = xt.mean(0), xt.std(0) + 1e-6
        bl[f"coneness_{layer}"] = (((x - mean) / std).to(w.device) @ w + b).cpu().numpy()
    blur_table = (
        bl.groupby(["length", "group"])
        .agg(
            n=("cone", "size"),
            score=("score", "median"),
            **{f"cos_{L}": (f"cos_{L}", "median") for L in c.LAYERS},
            **{f"coneness_{L}": (f"coneness_{L}", "median") for L in c.LAYERS},
        )
        .reset_index()
    )
    blur_table.to_csv(results / "blur_features.csv", index=False, float_format="%.4f")
    bl.to_csv(c.RUNS / "blur_cones.csv", index=False)

    # Summary.
    print(
        probes[probes["found"] != "colour"]
        .pivot_table(index="name", columns=["group", "found"], values="auc", sort=False)
        .round(3)
    )
    print(
        probes[probes["found"] == "colour"]
        .pivot_table(index="name", columns="group", values="auc", sort=False)
        .round(3)
    )
    print(knn.pivot_table(index=["layer", "bin"], columns="found", values="bg_share").round(3))
    print("PCA variance explained:", var.round(3))
    print(blur_table[["length", "group", "score", "cos_16", "coneness_16", "coneness_22"]].round(3))


if __name__ == "__main__":
    main()
