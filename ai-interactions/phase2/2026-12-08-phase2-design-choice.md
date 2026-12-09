# 2026-12-08: which hypotheses and which interactive view

Who: Riccardo Persello
Tool and model: Claude Code (Claude Sonnet 5.5)

## Important prompts

- "Pick the Phase II analysis from the analysis menu, and say what each choice costs." The AI asked Riccardo two questions in the app (`AskUserQuestion`):
  1. Which hypotheses to test? **Riccardo chose "H1 + H2 + H3 (Recommended)"**: size, camera and blur.
  2. Which interactive view? **Riccardo chose "Linked scatter (Recommended)"**: a projection of the cone features whose points link to crops, neighbours and a size histogram.

## What the AI suggested

- H1 (size and the FPN levels), H2 (camera: team) and H3 (blur through the layers), each tied to a Phase I finding, with two techniques each, so that every hypothesis has a check from a second technique (head score and probes; probes and neighbours; cosine and CKA).
- The linked scatter, because it shows the same cones the findings count: one point per cone, colour by outcome, hover for the crop and the head scores, click for neighbours.
- Grad-CAM as a fourth, smaller piece to show where the head's evidence lies.

## What we accepted, changed or rejected, and why

- Accepted H1 + H2 + H3 and the linked scatter as recommended. The other analyses on the analysis menu (for example the change from the COCO model) were not built; the time to the deadline was short, and these three tie directly to Phase I findings. D-RISE was left out because the paper reports about 70 s an image.
- Kept the Phase I palette so the figures read as one story with Phase I.

## Failure patterns noticed

- The first draft of the design listed techniques by their library names ("PCA, CKA, UMAP"). It was rewritten to name them as the course does (linear probes, nearest-neighbour examples, projection, similarity, Grad-CAM with a sanity check).

## What worked well

- Asking only the two questions that change the work, with a recommended option each, and doing the rest by default.
