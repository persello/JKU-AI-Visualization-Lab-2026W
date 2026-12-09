# 2026-12-08: analysis code, figures and the explorer

Who: Riccardo Persello
Tool and model: Claude Code (Claude Sonnet 5.5)

## Important prompts

- "Build one table of every labelled cone, the false boxes and some random background, with features pooled from the six layers, and cache it."
- "Write H1, H2 and H3 on top of that table, with tests, in the Phase I style, one point per figure."
- "Add Grad-CAM for small detected and missed cones, with a sanity check."
- "Build the linked scatter as one self-contained HTML file."

## What the AI suggested

- `cone_pass.py`, `cone_table.py`, `analysis.py`, `h1_size.py`, `h2_camera.py`, `h3_blur.py`, `gradcam.py`, `explorer.py` and `explorer_template.html`, each with tests (about 40 in all); figures through Phase I's `style()`, `OUTCOME_COLOURS` and `CLASS_COLOURS`; the `dataviz` skill for the figure rules (one hue per job, direct labels, a validated palette).

## What we accepted, changed or rejected, and why

- Accepted the structure (one shared table, one script per hypothesis). Reused Phase I's `size_analysis` through `sys.path`, instead of copying it, so a change to a Phase I definition shows up in Phase II.
- Rejected a first Grad-CAM that averaged gradients over the map (see failure patterns) and kept it only as a documented failed variant.
- Accepted splitting the explorer's "missed" group into Phase I's four outcomes after seeing the first version.
- Accepted loosening one test bound (a probe accuracy of 0.87 against 0.9 for a synthetic case); the chance level is 0.33, so 0.8 still fails a probe that learned nothing.

## Failure patterns noticed

- **Plausible method, useless result.** Pooled Grad-CAM ran without errors and drew maps, but the maps had no locality (under 9 % of the mass within 128 px). Only a number computed on a sample (the share of the map near the cone) showed it.
- **Wrong name from memory.** `h3_blur.py` called `analysis.linear_cka`, which does not exist; it is in `cone_pass.py`. Found when the run failed, after a background run had started.
- **Off-by-one in labels.** A figure had 11 bins and 10 axis labels (the `≥128` bin was missing), an IndexError.
- **A null result is easy to over-read.** The streak hypothesis (vertical blur makes false boxes that look like background) had only 22 false boxes; the data did not support it, and the write-up says "null result with 22 boxes", not "refuted".
- **IDE diagnostics out of date.** The editor showed unresolved imports from another environment; `uv run ty check` is the check that counts. Two real findings, an unused variable twice, were fixed.
- **Flaky network.** `uv add` timed out once; the exit code shown was from `tail`, not `uv`.

## What worked well

- Tests written with the code that check a property of the data (the head's class maps against the detector's scores, probe accuracy above chance with a shuffled-label control, a ring that excludes the box) caught the sign and index mistakes before any figure was drawn.
- Looking at every figure at slide size, and the explorer in a browser, before trusting it.
