# Phase II findings: what did the cone detector learn?

AI-aided pair: Riccardo Persello (k12455640) and Mark Berecz (k12518337). Generative AI (Claude Code) was part of the process; the records are in [`ai-interactions/phase2/`](../../ai-interactions/phase2/).

## Question

Phase I showed *that* detection falls with the cone's size in the image (recall 0.94 overall, but low for cones under 11 px) and with motion blur. Phase II asks **why, inside the model**:

1. **H1, size.** Does the model lose small cones, or does it see them and score them too low? Which pyramid level (P3, P4, P5) carries a cone of a given size?
2. **H2, camera.** Do the four test teams (four cameras, four tracks) change what the model sees, and is that shift as big as the one from size?
3. **H3, blur.** At which layer does motion blur break the representation, and does the neck repair it?

Data: the FSOCO test split used in Phase I, 962 images from four teams the model never saw in training, 19,089 labelled cones. Phase I's definitions are reused unchanged: size is the box height in pixels at the 1280 px model input, an outcome is *detected*, *box off*, *wrong class* or *missed* (same-class IoU ≥ 0.5, confidence ≥ 0.25), and the palette is Phase I's.

## Techniques

Named as the course names them. Each hypothesis uses at least two, and checks one against another.

| Technique | Used for | Control |
|---|---|---|
| Score read-out per FPN level (the head's class logits at P3, P4, P5) | H1 | none needed, it is the model's own output |
| Linear probes (Alain and Bengio) on pooled backbone and neck features | H1, H2 | shuffled labels; a size-only baseline |
| Nearest-neighbour examples in feature space | H2, explorer | other images only, so a cone is never its own neighbour |
| Projection (UMAP), with exact distances next to it | H2, explorer | the lecture's caveat: a projection distorts distances, so the claim rests on the full-space numbers |
| Similarity (cosine, linear CKA) | H3 | the sharp image against itself is 1.0 |
| Grad-CAM, pixel-wise gradient × activation | what evidence the head uses | sanity check after Adebayo et al.: randomise the head and compare |

Everything runs on one table of 28,841 boxes: the 19,089 labelled cones, 3,980 false boxes the model fired on, and 5,772 random cone-sized background boxes. Each box has features pooled (ROI align) from the six layers `backbone_p3/p4/p5` and `neck_p3/p4/p5`, and the head's peak score per level.

## Findings

### 1. Missed small cones are weakly scored, not invisible (H1)

![Head score peak by FPN level and cone size](figures/h1_levels.svg)

- **The level follows the size.** For cones under 11 px, 91–93 % of the head's best score comes from P3 (stride 8). From about 23 px P4 takes over, and from 64 px P4 carries 97–99.5 %. P5 (stride 32) only matters above 128 px (67 % of those cones), and there are few of them. A cone 6 px tall is smaller than one P3 cell, which is why it depends on one level.
- **Missed cones still score above background.** The median head score of missed cones is 0.17, against 0.67 for detected cones and 7·10⁻⁷ for background boxes. 30 % of missed cones are above the 0.25 threshold in the head (they miss on box or class), and 70 % are above 0.10.

![Score survival and precision-recall for small cones](figures/h1_recovery.svg)

- **A threshold trades, it does not fix.** For cones under 11 px, lowering the confidence threshold from 0.25 to 0.10 lifts recall from 0.85 to 0.89, but precision falls from 0.63 to 0.52. The model is not blind to small cones; its evidence for them is weak and mixed with false boxes.
- **A linear probe finds the missed cones too, and no better than the head.** Probes trained on detected cones and background (never on the missed ones) separate them with AUC 0.99–1.00 at every layer, and put 91–100 % of the missed cones above the 95th percentile of background (neck P3: 100 %). The head's own score does the same (99.8 %). So the features do hold "a cone", the head uses what is there, and the weakness is in the evidence itself. The probes also predict the box height with R² 0.92–0.97. (Table: `results/h1_probes.csv`.) This holds against random background; see the limitations.

Phase I's reading, "small cones have no evidence", becomes: **small cones have weak evidence, on one pyramid level.**

### 2. The camera is readable, but it is a smaller shift than size (H2)

![Probe accuracy for the team](figures/h2_probe.svg)

- **The team can be read from the features.** A linear probe predicts which of the four teams a cone came from with 67–76 % accuracy (chance 25 %, shuffled labels 25–26 %, a size-only baseline 29 %), on a sample balanced to 1,161 cones per team and split by image. So the model's features carry the camera, not only the cone.
- **But far less than size.**

![Distance between size groups and team groups](figures/h2_distances.svg)

  Cosine distance between group centroids (standardised neck P3 features): for the same size group the teams are on average 0.13 apart (small), 0.20 (medium) and 0.01 (large); between size groups of the same cones the distance is 1.45 (small–medium), 0.93 (medium–large) and 1.76 (small–large). Size moves the features several times as far as the camera does.
- **The model still scores teams differently at the same size.** Cones of 6–8 px: recall 0.58 on amz and 0.65 on eufs, but 0.93 on aristurtle and 0.92 on penn (`results/h2_team_scores.csv`). The shift is small in feature space and still decides which side of the threshold the cone falls on.
- **Missed cones sit among false boxes.** Of the 8 nearest neighbours (other images, full space) of a missed amz cone, on average 53 % are detected cones, 43 % are false boxes and 3 % background; for detected amz cones it is 84 %, 16 % and 0.02 %. A missed cone looks like the places where the model fires wrongly.

### 3. Blur changes the finest features most, and the neck does not repair them (H3)

![Similarity to the sharp image by layer and blur length](figures/h3_layers.svg)

120 images (30 per team), blurred by a line kernel of 4, 8 or 16 px, horizontal and vertical.

- **Small cones go first.** Recall on small cones falls from 0.89 sharp to 0.79 (4 px), 0.35 (8 px) and 0.003 (16 px, horizontal). Medium cones hold until 8 px (0.93) and fall at 16 px (0.49); large cones hardly change (0.98).
- **Damage is everywhere, and the finest levels carry most of it.** At 8 px horizontal, the linear CKA to the sharp image for small cones is 0.70 at backbone P3, 0.58 at backbone P4 and 0.63 at neck P3, against 0.74 at neck P4, 0.80 at neck P5 and 0.82 at backbone P5. At 16 px every layer is down to 0.20–0.35 except backbone P5 (0.62). The neck's P3 output is no more similar than the backbone's, so the neck does not repair the blurred small cones; the coarse levels only change less because they were never reading the small cone.
- **Direction matters little.** Vertical blur is a bit gentler on small-cone recall at 8 px (0.55 against 0.35).
- **The vertical-streak idea is not supported.** We expected false boxes under vertical blur to be streaks that look like background. Of the 22 false boxes found under 16 px vertical blur, 44 % have detected cones as neighbours and 11 % background (45 % other false boxes); horizontal 16 px (23 boxes): 78 % detected cones. With 22 boxes this is a null result, not a negative one.

### 4. What the head's evidence looks like (Grad-CAM)

![Grad-CAM, detected and missed cones](figures/gradcam_examples.svg)

- Pixel-wise gradient × activation maps, 80 cones in each of the groups small and medium, detected and missed (`results/gradcam_summary.csv`). The map is concentrated around the cone: 81 % of the attribution mass lies within 128 px for small detected cones and 71 % for small missed cones.
- **Displaced evidence for missed cones.** For small cones the share of the mass inside the box is 9 % for detected and 5 % for missed cones; the missed cones' evidence is more often in the ring around the cone. We read this as consistent with the weak-evidence finding, not as proof of a cause.
- **Sanity check passed.** After randomising the head, the maps no longer correlate with the trained ones (rank correlations between −0.03 and 0.11 over the four groups, with the same random head on every run).

![Grad-CAM mass by group](figures/gradcam_groups.svg)

### 5. The interactive explorer

[`explorer.html`](explorer.html) is one self-contained file (open it in a browser, no server). It shows 6,000 boxes in a UMAP of the neck P3 features (every non-detected cone is kept; the rest is a stratified sample).

- Colour by outcome, team, size, class or head score. The six outcomes are Phase I's four plus *false box* and *background*.
- Hover: the crop and the head's peak score at P3, P4 and P5. Click: the 8 nearest neighbours (computed in the full 128-D space, other images only), shown as crops and ringed on the map.
- Select a region with box or lasso to get its size histogram; filter by team, outcome and height.

What it shows at a glance: background forms its own cluster, and missed cones sit at the edge of the detected mass, between it and the false boxes (finding 2).

## Failed and weaker approaches

- **Pooled Grad-CAM.** Our first Grad-CAM, taking the gradient averaged over the map as in the original paper, from one head cell, gave maps with no locality (under 0.1 % of the mass inside the box and only 7–9 % within 128 px, where the pixel-wise version has 71–81 %). We kept it as `mode="pooled"` in `gradcam.py` and report the pixel-wise version. The AI's first draft used the pooled form as "the standard Grad-CAM"; only the numbers on the sample showed it was unusable for a one-cell target.
- **"Missed" as one group.** The explorer first lumped box-off, wrong-class and missed cones into one category, which hid that they sit in different places. We split it into Phase I's four outcomes.
- **Streaks.** The H3 hypothesis in finding 3.
- **File URLs.** The built-in browser refused a `file://` page of 12 MB, so we checked the explorer over a local http server. It needs no server for a user.

## Limitations

- **Random background is an easy negative.** The probes' AUC of 0.99+ against random background is high because those boxes look nothing like cones. The harder test is against false boxes (those the model fired on), which the explorer shows but the probe tables do not.
- **False boxes are only those the model fired on** (confidence ≥ 0.001 and not matching a label), so they are not a sample of "everything cone-like".
- **Small samples in some cells.** 120 images and 22 false boxes (H3 streaks), 80 cones per Grad-CAM group, 20–33 missed cones for aristurtle and penn in the neighbour table.
- **Descriptive, not causal.** CKA and cosine describe similarity; probes show information is present, not that the model uses it. The blur is a synthetic line kernel, not the blur of a moving car.
- **UMAP distorts distances.** The projection is for browsing; every claim above rests on distances and neighbours in the full space.
- **One model, one test split.** Nothing here says how another detector or camera behaves.

## Reproduce

From the repository root, with the weights in `runs/yolo26s-1280/weights/best.pt`, `data/fsoco5`, and Phase I's `runs/phase1/test/predictions.csv`:

```bash
uv run phase2/ai-aided/cone_table.py      # 28,841 boxes with pooled features, runs/phase2/
uv run phase2/ai-aided/h1_size.py         # finding 1
uv run phase2/ai-aided/h2_camera.py       # finding 2
uv run phase2/ai-aided/h3_blur.py         # finding 3
uv run phase2/ai-aided/gradcam.py         # finding 4
uv run phase2/ai-aided/explorer.py        # explorer.html
uv run pytest                             # tests
```

Figures go to `figures/` (SVG and PNG), tables to `results/`.
