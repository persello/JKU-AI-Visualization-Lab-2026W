# Phase II: what did the model learn?, human-only pair

Pair: Arteljana Saliasi

No generative AI, except code completion and looking things up in documentation.

## Question

Phase I found that the detector misses small cones (recall 0.77 below 6 px at the model input, 0.96 above 11 px) and that motion blur hurts small cones most. Phase II opens the model to ask **why**: does the model not *see* small and blurred cones at all, or does it see them and fail later?

We use the same model (`yolo26s-fsoco5.pt`), the same test split (962 images from the teams amz, aristurtle, eufs and penn; 19,089 labelled cones) and the Phase I outcome of every cone (`phase1/human-only/size_analysis.py`). "Found" means detected at confidence 0.25 with the right class and IoU ≥ 0.5; "not found" means missed, box off or wrong class. Size groups as in Phase I: small < 11 px, medium 11–32 px, large ≥ 32 px (cone height at the 1280 px model input).

## Techniques

1. **Linear probes per layer** (`analyse_features.py`). At the centre of every cone, and at 20 random background points per image, we read the output of eight layers: four backbone stages, the attention block and the three neck outputs P3, P4, P5 that the head reads. A logistic regression trained on half the images and tested on the other half tells (a) cone from background and (b) blue from yellow.
2. **Nearest neighbours and PCA of the neck features** (`analyse_features.py`). For every cone, its 10 nearest neighbours (cosine, standardised features) among the cones and background points of *other* images.
3. **Gradient × input saliency** (`saliency.py`). For 780 sampled cones (150 per size group and outcome; only 30 large cones are not found), the gradient of the logit of the head's best anchor for the cone's class, times the input.
4. **Occlusion** (`saliency.py`). The same cones with the cone's box, or the ring around it (box grown 3 ×), painted grey; we measure the change in the same logit.
5. **Features under motion blur** (`extract_features.py --blur`). A quarter of the test images under horizontal motion blur of 4, 8, 16 and 32 px (the Phase I blur test), following the same cone's features, probe output and score.

The internal score we read (the best anchor for each cone) agrees with the Phase I confidence of found cones: correlation 0.95, median difference 0.007.

## Findings

### 1. Blur is judged relative to the cone's own size

![Blur relative to size](figures/blur_relative_to_size.png)

Left: in pixels, blur seems to hurt small cones most, as Phase I found. Right: dividing the blur length by the cone's height puts all three size groups on **one curve**. A cone survives blur up to about half its height (94 % still found), is lost half the time between ½ and 1 × its height (68 %), and is gone beyond that (7 % at 1–2 ×, 0 % above). Small cones are not more fragile in kind: 8 px of blur is simply a lot for a 6 px cone.

![Blur in the features](figures/blur_features.png)

Inside the model, the P3 features of a blurred cone drift away from its sharp version (left), and the cone probe moves them from the *cone* side to the *background* side (right) at the same blur lengths where the detections disappear. The blurred cone is no longer represented as a cone; the head is not the problem.

### 2. Small cones live on the high-resolution path

![Colour probe by layer](figures/colour_probe_by_layer.png)

Blue and yellow can be told apart from the early layers for all sizes (≥ 0.96). For small cones this information fades in the deep backbone (0.79 at stride 32) and comes back in the neck's P3 output (0.96), where the upsampled deep features are joined with the stride-8 backbone features. P5 (stride 32) has lost it again (0.76). 96 % of small cones are scored by the stride-8 anchors. Small cones therefore depend on the skip connection that carries high-resolution detail into P3; the deep layers alone cannot resolve them.

### 3. Missed small cones are seen as cones, only weaker

![Cone probe, found and not found](figures/cone_probe_found_missed.png)

For small and medium cones, the P3 cone probe puts missed cones clearly on the cone side, far from background points (median log-odds: small found 7.6, small not found 5.5; background about −6). Their neighbours confirm it: only 2–7 % of a missed small cone's nearest neighbours are background points.

![Nearest neighbours](figures/neighbours_background_share.png)

![PCA of P3 features](figures/pca_p3.png)

In the PCA of the P3 features, missed small cones overlap the found small cones; neither overlaps the background. So a small cone is not missed because the model mistakes it for road or grass: the model represents it as a cone, but with less evidence, and the head's score falls below 0.25 (median score 0.09 for missed small cones, 0.67 for found ones).

**Large missed cones are different.** The 31 large cones that are not found sit near the background in every view: probe output near 0, about half of their neighbours are background points. These are rare (0.9 % of large cones) and look like cones the model does not recognise as cones at all, for example partly hidden or unusual ones.

### 4. Found cones are recognised from the cone itself; missed cones lean more on the surroundings

![Mean saliency maps](figures/saliency_mean_maps.png)

![Saliency shares](figures/saliency_shares.png)

The mean saliency is centred on the cone for every group, with a bright base for medium and large found cones (the cone's lower edge and stripes). For missed cones, less of it falls on the box (medium: 6 % against 8 %) and on the ring around it (17 % against 21 %), and it spreads further: the radius that holds half the saliency is 6.0 cone heights for missed medium cones against 5.1 for found ones (small: 8.6 against 6.9).

![Occlusion](figures/occlusion.png)

Occlusion agrees and shows it causally. Painting the cone grey removes found cones (logit change −6 to −16). Painting the *surroundings* grey does almost nothing to found cones (median −0.0 to −0.4) but lowers the score of the not-found cones (−0.7 small, −1.7 medium, −2.8 large). The model's weak evidence for the cones it misses comes partly from the context, not the cone.

![Saliency examples](figures/saliency_examples.png)

### 5. Some misses happen after the model has found the cone

For 216 of the 1,229 cones not found (18 %), the model does have an anchor with IoU ≥ 0.5 and a score above 0.25 for the right class. These cones are lost at non-maximum suppression or to a neighbouring box: 31 % of them overlap another labelled cone (IoU > 0.1), against 7 % of found cones. Part of the small-cone problem is cones in rows, far away, where boxes merge.

## Summary

| Phase I behaviour | What Phase II shows inside the model |
|---|---|
| Small cones are missed | They are represented as cones (P3), with weaker evidence; their detail survives only through the high-resolution P3 path; some are lost to NMS among neighbouring cones. |
| Blur hurts small cones most | Blur matters relative to cone height: beyond ½–1 × the height, the P3 features move to the background side. |
| A few large cones are missed | Their features look like background: not a size problem. |

## Limitations

- The probes are linear and use the feature at the cone's centre only.
- Saliency uses 780 sampled cones, and only 30 large cones that are not found.
- Blur is synthetic (horizontal line kernel), as in Phase I; real motion blur in video also has rolling shutter and compression.
- Our letterbox pads right and bottom; Ultralytics centres the padding. The scores still agree with Phase I (correlation 0.95).

## Reproduce

From the repository root, after `uv sync`, the data setup in the main README and `phase1/human-only/predict_test.py` (weights in `models/yolo26s-fsoco5.pt`):

```bash
cd phase2/human-only
uv run extract_features.py --blur   # runs/phase2/features.npz, blur.npz (about 10 min on a CPU)
uv run analyse_features.py          # results/probes.csv, neighbours.csv, blur_features.csv, cones_phase2.csv
uv run saliency.py                  # runs/phase2/saliency.csv (copied to results/); a GPU helps
uv run figures.py                   # figures/
```
