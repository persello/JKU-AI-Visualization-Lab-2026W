# Course material summary (Phase II / final presentation)

Sources (Moodle, course 43753, downloaded 2026-12-08): Lab 04 "VIS4AI Phase II Practical Examples" slides (A. Alnouri, 19.11.2026), "AI & Visualization Lab - Final Presentation Content", Lecture 06 "Generative AI & VIS".

## (a) Phase II practical-example slides (VIS4AI: "What did the model learn?")

Goal: design a visualization that shows patterns in how the model produces its outputs (Phase I asked "how does the model behave?").

Techniques shown (all are examples; "the design space is too broad", inventing your own is encouraged):
- **Projection plots** (DR of activations, e.g. t-SNE/UMAP) to see learnt ambiguity, learnt variation, and the modality gap in multi-modal models. Caveat: DR loses information and distorts. Mitigations: K-means in the high-dimensional space, or heatmaps of exact pairwise distances (ChannelExplorer, Rahat-uz-Zaman 2026; Humer et al. VISxAI 2023; Steinparz 2026).
- **Heatmaps / similarity matrices**: similarity or correlation of examples or classes; Jaccard similarity of strongly activated neurons shared by items of a class (Alsallakh 2017, class hierarchy in CNNs).
- **Example-level to neuron-level patterns**: describe neurons by the examples that activate them (NeuroCartography, Park 2021); aggregate activations per class.
- **Comparison across layers**: earlier layers = more generic features.
- **Comparison across training**: e.g. learning-rate effect on weight change (ProjectionPathExplorer, Hintereiter 2021).
- **Local explanation to higher-level insight**: top-activating images per neuron plus saliency maps, linked to a class (strawberry = red + dotted + bumpy + triangular); Clever-Hans prediction strategies for "horse" (source tags, hurdles; Lapuschkin 2019).
- **Comparing explanation techniques**: disagreement between techniques (Visagreement, 2025, tabular).
- Models/data in the examples: CNNs on ImageNet-style classes, activations/channels, CLIP-like multi-modal models, tabular models. Libraries: xplique, interpreto, DAAM (diffusion attention maps). Further reading: VISxAI workshop (visxai.io), trustmlvis.lnu.se.

Example "hypotheses" implied by the slides: a class's top neurons encode specific colour/texture/shape; similar classes share neurons (class hierarchy); the model uses spurious context (watermark, background) as a shortcut; early layers are generic and late layers class-specific; multi-modal embeddings of image and text are separated by a modality gap; different explanation methods disagree.

Good interaction: the slides do not define it explicitly. Implied: show findings directly in the plot, link views (example <-> neuron <-> class <-> layer), drill from overview to detail (detail-on-demand), compare across layers/epochs/techniques.

Organisation: feedback sessions in the two weeks after 19.11; final submission via Moodle Wed 09.12.2026; presentations Thu 10.12, Fri 11.12, Thu 17.12, attendance mandatory (online or in person), slot booking via Moodle.

## (b) Final presentation content guidelines

Slide tips: clean slides, meaningful visuals (no stock photos), no long text, one concise takeaway line per slide. Respect the time limit announced on Moodle (running short or long affects the grade). The time limit itself is NOT in the PDF.

Structure:
1. **Problem context**: dataset and task with an input-output example; model type (CNN, transformer, diffusion, ...); special notes affecting the investigation.
2. **Questions and expectations**: what you want to understand or prove, what motivated it, whether Phase II questions came from Phase I observations, and whether the two pairs pursued the same or different directions.
3. **Visual investigation and findings**:
   - Phase I: data/attributes used or derived (test split, generative-model attributes, perturbations, ...).
   - Phase II: internal model information used and how it was extracted; at least **two** visualization techniques per pair implemented (not all need to be shown).
   - Both phases: data processing, why the design is suitable, how it evolved, approaches that failed (especially for the AI-aided pair), same/different directions.
   - Findings: answers found, expectations confirmed or contradicted, visual evidence, similarities and differences between pairs. Show findings directly on the visualizations.
4. **AI reflection** (see below).

Grading hints: a visualization that shows no meaningful finding is not a successful design (may be shown briefly as a failed design with an explanation why). Be selective; redundant, inconclusive or badly discussed visualizations cost points. The presentation must be self-contained for the top grade. Optional `suppl.md` in the repo root (images plus explanations and findings) can give bonus points if good, and deductions if bad.

AI-aided pair additionally: report failed approaches; AI reflection covering both phases:
1. Different questions or directions between pairs: did AI suggest ones the human-only pair missed, and vice versa?
2. Design differences: did AI help with alternatives, implementation, refinement? Inappropriate suggestions or implementation issues introduced by AI?
3. Similar findings? Findings one pair missed? AI-caused misinterpretations?
4. Main reflection (must be discussed): where AI was most/least helpful, where human intervention mattered, how the way of working evolved and best practices.
5. Support with examples.
How AI interactions must be reported: NOT specified in these PDFs (only "support your reflection with examples"). Check Moodle assignment text or the repo's own README for the logging format.

## (c) Lecture 06 (Generative AI & VIS), relevant to AI4VIS reflection

- GenAI4VIS vs Vis4GenAI; open questions: workflow, modality (text/voice/mixed), agentic setup per use case; AI-enabled VA workflow (Buhler et al. 2025).
- Image synthesis for vis: "It looks sexy but it's wrong" (Ziman 2025), tension between creativity and accuracy.
- Prompt-to-vis / dashboards from LLMs (Claude dashboards, RidgeAI from image or sketch).
- Bertini's list of what to ask an AI about data (describe data, suggest questions, interpret results, alternative visualizations, explain transparency) and five strategies: be specific, use coding tools/notebooks, ask for interpretation, ask for guidance, ask "what else?".
- Lecture experiment: try several LLMs, compare behaviour across models, document interesting findings.
