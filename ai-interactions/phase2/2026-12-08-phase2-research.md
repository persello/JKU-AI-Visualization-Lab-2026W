# 2026-12-08: research on methods and course requirements

Who: Riccardo Persello
Tool and model: Claude Code (Claude Sonnet 5.5, with sub-agents for reading and searching)

## Important prompts

- "Find what the course expects from Phase II and the final submission, and which explainable-AI techniques the course names" (sub-agents read the Moodle page through Claude in Chrome, and last year's lecture list).
- "Find the sources for Grad-CAM on detectors, FPN levels and small objects, representation similarity (CKA), projection pitfalls and domain shift, and mark what was read and what only seen in a snippet."

## What the AI suggested

- `research/course.md` (requirements, with the Moodle wording) and `research/methods.md` (sources, each marked [V] read, [S] snippet only, [U] unverified or inference).
- Using the technique names from the lectures, Grad-CAM with the sanity check of Adebayo et al., linear CKA as descriptive, and exact distances next to every projection.

## What we accepted, changed or rejected, and why

- Accepted the [V] sources as the basis for method choices; every [S] and [U] claim was either left out of the write-up or phrased as an inference.
- Did not use EigenCAM: it gives one map per layer rather than one per cone, so it cannot show why one small cone is missed. This is our reading of the sources ([U] for the anchor-free head).

## Failure patterns noticed

- Some searches and fetches timed out or returned only snippets; the sub-agents marked these, which is why the tags exist. No source in the list was found to be invented, but the YOLO26-specific pitfalls for Grad-CAM had no source at all, so we tested them (see the implementation record).
- Our own code and Phase I findings were not available to the research sub-agents beyond what their brief said; they could not tell which findings were already settled.

## What worked well

- Tagging every claim by how it was checked, so the final write-up could cite only what was read.
