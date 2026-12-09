// Final presentation, end of Phase II. Recorded, 10 minutes at most: going over costs points.
// The slide deck is submitted too. The course asks for one story: problem and motivation,
// methods and findings of both pairs for Phase I and then Phase II, the AI4Vis reflection,
// and a conclusion.
//
// Time budget (speaker notes repeat it per slide):
//   problem and model 1:00 · Phase I 3:00 · Phase II 3:00 · AI4Vis reflection 2:00 ·
//   conclusion 1:00 = 10:00
//
// From the repository root:
//   typst compile --root . --input mode=handout      slides/final.typ slides/final.pdf
//   typst compile --root . --input mode=presentation slides/final.typ slides/final-presentation.pdf

#import "template/slides-template.typ": *
#import "team.typ": *

#show: jku-theme.with(
  config-info(
    course: course,
    title: title,
    subtitle: [Final presentation],
    group: group,
    author: everyone,
    date: datetime(year: 2026, month: 12, day: 9),
    institution: institution,
  ),
)

#title-slide()

= Problem and motivation

== Cone detection

- Formula Student Driverless cars find the track from the cones on both sides.
#pause
- Our question: how does detection change with the cone's distance and motion?
#pause
- The cones that matter most for planning are the far ones, and those are only a few pixels tall.

#speaker-note[About 0:30.]

== Model and data

- YOLO26s, pretrained on COCO, fine-tuned on FSOCO: blue, yellow, orange, large orange and unknown cones.
#pause
- FSOCO split by team, so validation and test teams are never seen in training.
#pause
- Data: 962 unseen test images (19,089 cones from 4 teams), synthetic motion blur, and onboard race videos.

#speaker-note[About 0:30.]

= Phase I: how does the model behave?

== Common direction

- Main questions: how does detection degrade with cone distance (pixel height) and vehicle motion?
#pause
- Data: the FSOCO test split, horizontal motion-blurred copies, and onboard race footage.
#pause
- First visualization: detection recall and confidence against cone bounding-box height.

#speaker-note[About 0:20.]

== Human-only pair

#names(pair-a), without GenAI.

#pause

- Method: matched all detections down to confidence 0.001 against ground-truth labels (IoU ≥ 0.5), binned by input height and blur length.
#pause
- Finding: recall drops from 0.99 (> 23 px) to 0.77 (< 6 px), and sideways blur destroys a cone once blur exceeds its own width.

#speaker-note[About 0:30.]

== Recall falls below 16 px, fastest for orange

#block(
  height: 1fr,
  width: 100%,
  image("../phase1/human-only/figures/recall_by_size.svg", width: 100%, height: 100%, fit: "contain"),
)

#speaker-note[About 0:50.]

== AI-aided pair

#names(pair-b), with GenAI.

#pause

- Method: compared 962 static test images against 2,830 dynamic video frames (`fs_east.mp4`, 154k+ detections), tracking box height and radial distance from frame center.
#pause
- Finding: median confidence drops by ~0.21 in live video (0.73 vs. 0.52) and rolls off near distorted frame edges (> 900 px).

#speaker-note[About 0:30.]

== Median confidence drops from 0.73 (static) to 0.52 (video)

#block(
  height: 1fr,
  width: 100%,
  image("../phase1/ai-aided/figures/static_vs_video_comparison.png", width: 100%, height: 100%, fit: "contain"),
)
#speaker-note[About 0:50.]

= Phase II: what did the model learn?

== Common direction

- Phase I findings we explain: why small and blurred cones are missed, and why confidence drops in live video.
#pause
- The pairs swap: #names(pair-b) without GenAI, #names(pair-a) with it.

#speaker-note[About 0:20.]

== Human-only pair

#names(pair-b), without GenAI.

#pause

- Techniques: layer-wise linear probes + k-NN under motion blur, combined with gradient × input saliency and region occlusion.
#pause
- What they show together: blur is relative to cone height (crossing into background features at ½–1× height); missed small cones are still seen as cones in P3, only weaker and more reliant on surrounding context.

#speaker-note[About 0:30. Each pair uses at least two techniques and compares or combines them.]

== Motion blur pushes P3 features into background space

#block(
  height: 1fr,
  width: 100%,
  image("../phase2/human-only/figures/blur_features.png", width: 100%, height: 100%, fit: "contain"),
)

#speaker-note[About 0:50.]

== AI-aided pair

#names(pair-a), with GenAI.

#pause

- Techniques: the head's score at each FPN level and linear probes (size); nearest neighbours and distances (camera); CKA (blur); Grad-CAM with a sanity check.
#pause
- Together: a small cone is read at one pyramid level (P3 for under 11 px), and the cones Phase I called #alert[missed] are #alert[weakly scored, not invisible]. The team is readable from the features, but a smaller shift than size; blur changes every layer.

#speaker-note[About 0:30. Each question uses two techniques that check each other: the head's own score and the probes agree that missed cones are not blank; the distances and the neighbours agree that the camera is a smaller shift than size.]

== Missed small cones score low, not zero

#block(
  height: 1fr,
  width: 100%,
  image("../phase2/ai-aided/figures/h1_recovery.svg", width: 100%, height: 100%, fit: "contain"),
)

#speaker-note[About 0:50. Left: the head's score for detected cones, missed cones and background boxes; the missed cones sit far above background, median 0.17 against 0.67 for detected cones. Right: for cones under 11 px, lowering the threshold from 0.25 to 0.10 gains 4 points of recall (0.85 to 0.89) and costs 11 points of precision (0.63 to 0.52): the evidence is weak and mixed with false boxes.]

== Explorer: missed cones sit between detected cones and false boxes

#block(
  height: 1fr,
  width: 100%,
  image("../phase2/ai-aided/figures/explorer.png", width: 100%, height: 100%, fit: "contain"),
)

#speaker-note[About 0:20, or show it live: open phase2/ai-aided/explorer.html. Each dot is a cone, a false box or a background box, placed by a UMAP of the neck P3 features. Hover for the crop and the score per level, click for the eight nearest neighbours in the full feature space. Background is its own island; the red missed cones gather at the edge of the detected mass.]

== More views of the same model

#let fig(path, caption) = block(width: 100%, height: 100%)[
  #align(center, text(size: 0.55em, fill: jku-grey)[#caption])
  #v(-0.2em)
  #image(path, width: 100%, height: 88%, fit: "contain")
]
#grid(
  columns: (1fr, 1fr),
  rows: (1fr, 1fr),
  gutter: 0.5em,
  fig("../phase2/ai-aided/figures/h2_distances.svg", [Camera is a smaller shift than size]),
  fig("../phase2/ai-aided/figures/h3_layers.svg", [Blur changes every layer]),
  fig("../phase2/ai-aided/figures/h2_probe.svg", [The team can be read from the features]),
  fig("../phase2/ai-aided/figures/gradcam_examples.svg", [Grad-CAM: detected and missed cones]),
)

#speaker-note[No talking time planned: shown for the viewer. Camera: centroid distances and nearest neighbours. Blur: similarity to the sharp image per layer. Team probe: 67 to 76 percent against 25 percent chance. Grad-CAM: evidence for missed small cones is displaced from the cone.]

= AI4Vis reflection

== What we found

- Found by only one pair: video confidence drop and radial edge roll-off (AI-aided Phase I); context reliance via occlusion and NMS merging (Human-only Phase II); interactive UMAP explorer and CKA/camera-shift probes (AI-aided Phase II).
#pause
- Visualization choices: interactive Plotly dashboards & UMAP explorer (AI-aided) vs. label-grounded static distributions, linear probes, and occlusion metrics (Human-only).

#speaker-note[About 0:30. Both phases.]

== How we worked

- Breadth and depth: GenAI accelerated broad visual exploration and interactive tooling; human-only work went deeper into label-matched validation and causal occlusion tests.
#pause
- Speed, and the time spent checking AI output: AI generated working scripts in minutes, but debugging silent bugs took substantial human review.
#pause
- Confidence in the conclusions, and the evidence for it: highest when both pairs' independent methods converged (e.g., missed small cones are weakly scored in P3, not invisible).

#speaker-note[About 0:30.]

== Where GenAI failed

- Silent geometry bug (Phase I): Copilot hardcoded the image center at (640, 640) instead of reading 1920×1080 video dimensions, distorting radial edge distances past 1400 px.
#pause
- Unbounded trendlines & codec assumptions (Phase I): AI added linear OLS trendlines that predicted confidence > 1.0 and defaulted to incompatible video/CSV schemas without human inspection.

#speaker-note[About 0:30. From the AI interaction records of both phases.]

== What worked

- Anchoring AI prompts to shared ground-truth schemas and exact mathematical formulas before generating plots.
#pause
- Using human-only mathematical sanity checks (such as physical pixel bounds and label-matched baselines) to validate every AI-generated visual.

#speaker-note[About 0:30.]

= Conclusion

== What we learned

- About the model: YOLO26s relies on high-resolution P3 skip connections for small cones; missed detections are weak-evidence representations (not background confusion), whereas motion blur smears small cones into background space once blur reaches ½–1× cone height.
#pause
- About GenAI in the visualization pipeline: AI excels at rapid prototyping and interactive exploration, but rigorous visual analytics requires human domain checks to catch silent bugs and establish causal evidence.

#speaker-note[About 1:00.]
