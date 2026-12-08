# Phase I results: detection against cone size and motion blur

Facts and figures for the midpoint slides. Everything is on the test split: 4 teams that are not in the training split. The figures are in `figures/` (SVG for Typst, PNG for a quick look), the numbers in `results/`. "Recall" counts a labelled cone as detected when a box of the same class has IoU ≥ 0.5 and confidence ≥ 0.25.

## Placing a figure on a slide

The figures are drawn at the size of a slide's content area (24.8 × 11.5 cm), so their text keeps its size. In `slides/midpoint.typ`, replace a `#slot[...]` with:

```typst
#block(height: 1fr, width: 100%, image("../phase1/human-only/figures/recall_by_size.svg", width: 100%, height: 100%, fit: "contain"))
```

## Which figure for which slide

| Slide in `midpoint.typ` | Figure | Point |
|---|---|---|
| Problem / cone detection | `example_amz.png` | Far cones are a few pixels tall; the misses (red) and loose boxes (green) are all at the horizon |
| Human-only: key visualization | `recall_by_size.svg` | Recall falls below about 16 px, and much faster for orange and large orange |
| Human-only: finding 1 (distance) | `outcome_by_size.svg` | Small cones are mostly missed outright, not given the wrong class |
| Human-only: finding 2 (motion) | `blur_effect.svg`, with `blur_examples.png` | Motion blur as long as a cone is wide removes it; small cones go first, and sideways blur hurts them more |
| Human-only: real motion, or next steps | `video_motion.svg`, with `video_frames_aPPk06QK_ME.png` | On real video the detector still finds cones while driving; the tracker loses most of them |
| Backup, or the comparison | `recall_by_team.svg` | The camera matters as much as the size |
| Backup | `confidence_by_size.svg` | Correct boxes get less confident as cones get smaller |
| Backup, for the video | `runs/phase1/videos/<video>/<video>.mp4` | The annotated videos (not in git); a few seconds make a good clip |

The other examples (`example_aristurtle.png`, `example_eufs.png`, `example_penn.png`) show the same pattern on the other teams.

## The data

- 962 test images from 4 teams: amz 581, aristurtle 165, eufs 99, penn 117. amz has 54 % of the cones, so it weighs most in every overall number.
- 19,089 labelled cones: blue 8,750, yellow 7,896, orange 1,836, large orange 467, unknown 140.
- Image sizes go from 920 × 760 to 2872 × 2328 px. The model resizes the long side to 1280 px, so the cameras are scaled by 0.45 to 1.39.
- At the model input, the median cone is 14.3 px tall, and a third of the cones (33 %) are under 11 px.
- Test mAP50 is 0.853 by Ultralytics `val` (mAP50-95 0.550), close to the validation split's 0.834. Our own matching gives 0.840. At confidence 0.25, recall is 0.936 and precision 0.816.

## Finding 1: distance (cone size in the image)

- Recall is 0.99 for cones taller than 23 px. It falls to 0.90 at 8–11 px, 0.82 at 6–8 px and 0.77 below 6 px (`results/by_size.csv`).
- Precision falls harder: 0.97 above 23 px, 0.42 below 6 px. Of the 4,019 false detections, 3,432 (85 %) are boxes under 11 px, and 3,293 (82 %) are on background with no labelled cone nearby.
- What happens to the small cones (below 6 px): 77 % detected, 15 % missed, 7 % a box of the right class that is too far off (IoU 0.1–0.5), 1 % wrong class (`outcome_by_size`).
- By class (`results/by_size_class.csv`):
  - Blue and yellow hold up best: 0.82 and 0.83 recall below 6 px.
  - Orange drops to 0.49 below 6 px and 0.67 at 6–8 px.
  - Large orange drops earlier and further: 0.41 at 11–16 px, 0.28–0.30 at 6–11 px. It is the class whose recall falls at the largest size.
  - Unknown is 0.15 below 6 px. Its median height is 8 px, so these are probably cones too small for the labellers to tell the colour.
- Wrong class happens to small cones: their median height is about 0.6 times the median of their class. The swaps are between similar colours (`results/wrong_class.csv`): orange given as yellow 26 times and as large orange 14; large orange as orange 21 and as yellow 12; blue as yellow 31; yellow as orange 21, as large orange 18 and as blue 10.
- Confidence of the correct boxes falls with size: median 0.93 above 64 px, 0.77 at 11–16 px, 0.58 below 6 px. The median stays above the 0.25 threshold, so the threshold is not what removes most small cones (`confidence_by_size`).
- The team matters (`recall_by_team`). In the smallest bin, recall is 0.86 for aristurtle and 0.79 for penn, but 0.12 for amz (66 cones, so a wide interval). At 6–8 px it is 0.92–0.93 for aristurtle and penn and 0.58 for amz. Measured in original image pixels, the curves move closer, but amz stays lowest. Size alone does not explain the misses: the camera or the image quality of a team counts too.

## Finding 2: motion (synthetic motion blur)

FSOCO has no motion labels, and its neighbouring images are about a second apart, too far to follow a cone. So the test images were blurred on purpose: each image is resized to the model input and smeared along a straight line 4, 8, 16 or 32 px long. Horizontal blur stands for sideways motion (turning), vertical blur for pitch and vibration. The labels stay valid. `blur_examples.png` shows what each setting looks like. Numbers are in `results/blur.csv`.

- Blur hurts small cones first. Recall drops once the blur is about as long as the cone is wide:
  - Small cones (under 11 px, 6,351 cones): 0.85 without blur, 0.75 with 4 px horizontal blur, 0.32 with 8 px and 0.005 with 16 px.
  - Medium cones (11–32 px): 0.97, then 0.92 with 8 px, 0.45 with 16 px and 0.01 with 32 px.
  - Large cones (32 px and up): 0.99, then 0.97 with 16 px and 0.61 with 32 px.
- Direction matters for small cones. With 8 px of blur, recall is 0.32 horizontally and 0.50 vertically. Cones are narrower than they are tall, so a sideways smear of the same length covers more of the cone. For medium and large cones the two directions are close (medium, 16 px: 0.45 horizontal, 0.39 vertical).
- Vertical blur also makes false detections. With 16 px of vertical blur, precision drops to 0.52 overall and 0.07 for small boxes. With horizontal blur it stays at 0.84. The vertical streaks look like thin cones (`blur_examples.png`).
- Distance and motion add up: a far cone is lost with much less motion than a near one.

## Real motion: onboard videos

Three onboard videos from Formula Student driverless events (links in the README), about 300 MB, in `data/videos/` and not in git. They have no labels, so recall cannot be measured. Each video has stretches where the car stands and stretches where it drives, with the same camera, place and light. Image motion is measured with optical flow and is shaded where the car stands (`video_motion.svg`, `results/video_motion.csv`).

- The detector keeps finding cones while the car drives. Mean cones detected per frame, standing against driving: Chalmers 16.3 against 12.2, KA-RaceIng 59.6 against 33.1, BCN 42.7 against 28.0. Fewer, but the view changes too (start areas hold many cones), so this alone does not show that motion hides cones.
- The tracker downstream loses most of them in motion. Ultralytics' BoT-SORT keeps 46–64 % of the detected cones while the car stands, but only 18 % (Chalmers), 34 % (KA-RaceIng) and 32 % (BCN) while it drives. The likely reason: the tracker matches boxes by overlap, and a cone that jumps further than its own size between two frames has none, so its track is never confirmed. Example (`video_frames_aPPk06QK_ME.png`): standing, 68 cones detected and 46 tracked; driving, 23 detected and 0 tracked.
- So on these videos the model is the robust part and the tracker, with its default settings, the weak one. The tracker is outside the model, but it decides what the car finally gets to see.
- `video_stability.svg` and `video_timeline.svg` describe the tracks (coverage, dropouts, fragments). They measure detector and tracker together, so use them only with that caveat.
- The Chalmers video is 2560 × 1080 with a wide lens and a drawn path on top, a different picture from the FSOCO cameras.

## Caveats

- Box height stands for distance, but the four cameras differ in resolution, lens and mounting, so the same height is not the same distance across teams.
- The intervals come from resampling whole images. Images of one team are frames of the same runs, so the intervals are somewhat too narrow.
- FSOCO's neighbouring images are about a second apart, too far to follow a cone between them, so real motion could not be measured on FSOCO. The synthetic blur is a straight line, uniform over the whole image. Real blur depends on the cone's distance and the car's rotation, and rolling shutter adds its own distortion.
- All numbers use one threshold (0.25, the Ultralytics default).

## Next steps

- Real motion with labels: label a few hundred frames of one onboard video (or find a labelled sequence) to measure recall while driving, not only detection counts.
- Tracking: try a tracker that predicts where a cone moves (a motion model, or matching by centre distance), to see if the losses in motion go away.
- Phase II (inside the model): why small orange cones turn into yellow ones, why amz images fail earlier than the other teams', and what the network sees in a blurred cone.

## Reproduce

```bash
uv run phase1/human-only/predict_test.py    # a few minutes
uv run phase1/human-only/size_analysis.py   # seconds
uv run phase1/human-only/examples.py        # seconds
uv run phase1/human-only/blur_test.py       # about 10 minutes for the 9 settings (Apple GPU)
uv run phase1/human-only/blur_analysis.py   # seconds
uv run phase1/human-only/video_track.py data/videos/*.mp4    # about 8 minutes
uv run phase1/human-only/video_detect.py data/videos/*.mp4   # under a minute
uv run phase1/human-only/video_motion.py    # about a minute the first time (optical flow)
uv run phase1/human-only/video_stability.py # seconds
```
