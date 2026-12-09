# 2026-12-08: planning session hands Phase II to fresh agents

Who: Riccardo Persello
Tool and model: Claude Code (Claude Opus 5.5 for planning; Claude Sonnet 5.5 for the session that did the work)

## Important prompts

- Riccardo's planning session (the one that had prepared the repository) started a new Claude Code session and gave it the whole of Phase II for the AI-aided pair: design, analysis, figures, interactive view, write-up, AI records, reflection and slides, ending in a pull request. The brief listed hard rules, among them: never read, fetch or diff the other pair's branch or `phase2/human-only/`; Python only with uv, ruff and ty clean; commit only to `phase2-ai-aided`; do not merge.
- Later the planning session added three wishes quoted from Riccardo: use beautiful visualisations, use explainable-AI techniques where they fit, and learn from last year's course lectures.

## What the AI suggested

- The planning session handed design and analysis to a fresh agent on Sonnet, to keep the two pairs' Phase II work independent. The working session then gave the same independence rule to every sub-agent it started.

## What we accepted, changed or rejected, and why

- Accepted. The two pairs' Phase II results are compared in the final video, so each pair has to reach its findings on its own. The working session did not open the other pair's branch or `phase2/human-only/` (only its stub README on `main`), and only used Phase I material that is on `main`.
- Riccardo's three extra wishes were taken into the design: the Phase I palette and `style()` for every figure, techniques named as the course names them, and the lectures of 2025W as a source for those names. Nothing was downloaded from the 2025W Moodle course.

## Failure patterns noticed

- A brief of this size is a handover: the working session had no memory of why the planning session chose `features.py` the way it did, and had to rediscover it from the code and the tests. Good tests and a written plan carried it; a hand-over by chat alone would not have.

## What worked well

- Hard rules written at the top of the brief, repeated to every sub-agent, and checked at the end (no `arteljana` branch commands were run).
- Splitting the AI use into records by topic as it happened, rather than reconstructing them afterwards.
