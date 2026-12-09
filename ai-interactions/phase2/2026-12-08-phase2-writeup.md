# 2026-12-08: findings, reflection and slides

Who: Riccardo Persello
Tool and model: Claude Code (Claude Sonnet 5.5)

## Important prompts

- "Write `FINDINGS.md`: the question, the techniques, the findings with figures, the failed approaches, the limits and how to reproduce."
- "Fill the AI-aided Phase II slides, 1:30 with speaker notes, and the Phase II reflection."

## What the AI suggested

- `FINDINGS.md`, the README sections, this set of records, the Phase II part of `ai_reflection_midpoint.md` and the two slides.

## What we accepted, changed or rejected, and why

- Before accepting `FINDINGS.md`, every number in it was compared with the CSV in `results/`. Three claims were wrong and were rewritten: the blur result said the neck "recovers" similarity, but neck P3 is no more similar to the sharp image than backbone P3 (0.63 against 0.70 at 8 px); the probe result said probes find missed cones, but the head's own score finds them equally (99.8 %); and a size-against-camera ratio of "about ten" was replaced by the distances.
- The sentence "the team can be read from the features" was kept, but with the 67–76 % accuracy and its controls.

## Failure patterns noticed

- **Summary drifts from the table.** The AI's own working notes had turned a mixed result into a clean story ("the FPN repairs blur"). A table lookup was needed to see that it was not true.
- **Phase I wording carried into Phase II.** "No evidence for small cones" had to become "weak evidence", because the new data show missed cones score well above background.

## What worked well

- Treating the write-up as something to check, not to proofread: one pass against `results/*.csv` for each number.
