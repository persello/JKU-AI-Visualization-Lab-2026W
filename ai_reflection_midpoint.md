# Reflection on GenAI use in Phase I

AI-aided pair (Phase I):

- Eram Ansari, k12315344
- Arteljana Saliasi, k12542264

## What we used GenAI for

GitHub Copilot wrote all the code in `phase1/ai-aided/`: inference on the test split (962 images) and on an onboard video (FS East), and the Plotly charts of confidence against cone size, class, distance from the image centre, and still images against video. We chose the questions, the settings (`imgsz=1280`, `conf=0.1`) and the charts. The prompts are in [`ai-interactions/phase1/ai-interactions.md`](ai-interactions/phase1/ai-interactions.md). We also used Claude Code to turn the charts into images for the slides and to draft the slide text and this reflection, which we checked and edited.

## What worked

Each script worked within one or two prompts, much faster than writing it ourselves. Detailed prompts that listed every column, path and parameter gave the best code. The interactive charts made it easy to zoom in on small cones.

## Where it failed

- The video script assumed a 640 × 640 image centre, so distances were wrong on 1080p video.
- OpenCV could not read the AV1 video; we re-downloaded it in H.264.
- The straight trend lines go above a confidence of 1 and do not fit a curve that levels off.
- Class colours differ between charts.

The code always ran without errors. The mistakes were in what it computed or showed, so we only found them by checking the output against what is possible.

## How sure we are

Confidence drops from a median of 0.73 on still images to about 0.53 on video, and unknown and large orange cones get the lowest confidence. We trust both directions, but the video result comes from one video. We looked only at confidence, not at the labels, so we cannot say how many cones were missed. The human-only pair matched every box to the labels, so their results rest on firmer evidence. Both pairs agree that small cones are the weak point and motion makes it worse.

## For Phase II

Without GenAI, we will compare detections with the labels from the start, choose each chart's encoding ourselves, and check every number against what is possible before reading a chart.

---

# Reflection on GenAI use in Phase II

AI-aided pair (Phase II):

- Riccardo Persello, k12455640
- Mark Berecz, k12518337

## What we used GenAI for

Claude Code (Claude Sonnet 5.5) did the research on methods, wrote all the code in `phase2/ai-aided/` with its tests, drew the figures and the interactive explorer, and drafted `FINDINGS.md`, the READMEs, the records and the slides. We chose the questions: three hypotheses from Phase I (size, camera, blur), each checked by two techniques, and a linked scatter as the interactive view. The records, by topic, are in [`ai-interactions/phase2/`](ai-interactions/phase2/).

## What worked

- A shared table of every cone, false box and background box with features from six layers, so every hypothesis ran on the same data and the figures can be traced to rows.
- Tests that check a property of the data, not only the code: they caught a wrong scale, a probe that learned nothing and an index mistake before any figure was drawn.
- The hand-written controls (shuffled labels, a size-only baseline, a randomised head, exact distances next to the projection) kept each claim from resting on a picture alone.
- The AI marked what it had read and what it had only seen in a search snippet, so we could cite only the first.

## Where it failed

- **Plausible method, useless result.** The first Grad-CAM ran and drew maps, but they had no locality. A number computed on a sample showed it; the figure alone did not. We report it as a failed approach.
- **A story that drifted from the table.** The AI's notes said the neck "repairs" blur and that probes find missed cones better than the head. Checked against the tables, neither held (neck P3 is no more similar to the sharp image than backbone P3; the head's own score finds the missed cones as well as the probes). We rewrote both.
- **Wrong names and small slips from memory:** a function that does not exist, one label too few on an axis, a wrong channel count in a docstring (in the setup session).
- **Over-reading small samples.** The streak idea rests on 22 false boxes; it is a null result, not a refutation.

## How sure we are

We trust the size result most: a 6 px cone is read at one pyramid level, and the missed cones score far above background, so the weakness is in weak evidence rather than none. The camera and blur results are descriptive: the team can be read from the features but is a smaller shift than size, and blur changes every layer. Limits: random background is an easy negative; the blur sample is 120 images; probes show information is present, not that the model uses it; one model and one test split. Details in [`FINDINGS.md`](phase2/ai-aided/FINDINGS.md).

## Best practices we would keep

Ask for a number that can fail, next to every picture. Check every figure and every sentence of the write-up against the CSV it comes from. Give each sub-agent the rules (independence, tools, style) in its brief and verify them at the end.

## Comparison with the human-only pair

TODO (group): compare what the human-only pair found in Phase II, and how the two ways of working differed in breadth, speed and confidence. Not written by the AI-aided pair alone.
