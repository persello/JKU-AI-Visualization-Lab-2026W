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
- #todo[Why it matters]

#speaker-note[About 0:30.]

== Model and data

- YOLO26s, pretrained on COCO, fine-tuned on FSOCO: blue, yellow, orange, large orange and unknown cones.
#pause
- FSOCO split by team, so validation and test teams are never seen in training.
#pause
- #todo[Data used in the analysis]

#speaker-note[About 0:30.]

= Phase I: how does the model behave?

== Common direction

- Main questions: #todo[...]
#pause
- Data: #todo[...]
#pause
- First visualization: #todo[...]

#speaker-note[About 0:20.]

== Human-only pair

#names(pair-a), without GenAI.

#pause

- Method: #todo[...]
#pause
- Finding: #todo[...]

#speaker-note[About 0:30.]

== #todo[Visualization title]

#slot[Key visualization of the human-only pair]

#speaker-note[About 0:50.]

== AI-aided pair

#names(pair-b), with GenAI.

#pause

- Method: #todo[...]
#pause
- Finding: #todo[...]

#speaker-note[About 0:30.]

== #todo[Visualization title]

#slot[Key visualization of the AI-aided pair]

#speaker-note[About 0:50.]

= Phase II: what did the model learn?

== Common direction

- Phase I findings we explain: #todo[...]
#pause
- The pairs swap: #names(pair-b) without GenAI, #names(pair-a) with it.

#speaker-note[About 0:20.]

== Human-only pair

#names(pair-b), without GenAI.

#pause

- Techniques: #todo[technique 1] and #todo[technique 2]
#pause
- What they show together: #todo[...]

#speaker-note[About 0:30. Each pair uses at least two techniques and compares or combines them.]

== #todo[Visualization title]

#slot[Key visualization of the human-only pair]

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

- Found by only one pair: #todo[...]
#pause
- Visualization choices: #todo[...]

#speaker-note[About 0:30. Both phases.]

== How we worked

- Breadth and depth: #todo[...]
#pause
- Speed, and the time spent checking AI output: #todo[...]
#pause
- Confidence in the conclusions, and the evidence for it: #todo[...]

#speaker-note[About 0:30.]

== Where GenAI failed

- #todo[Failure pattern 1]
#pause
- #todo[Failure pattern 2]

#speaker-note[About 0:30. From the AI interaction records of both phases.]

== What worked

- #todo[Practice 1]
#pause
- #todo[Practice 2]

#speaker-note[About 0:30.]

= Conclusion

== What we learned

- About the model: #todo[...]
#pause
- About GenAI in the visualization pipeline: #todo[...]

#speaker-note[About 1:00.]
