# Data Stream Mining Research Paper - Final Checklist

Use this checklist before the final submission. A checked item means the group has **verified** it, not merely discussed it.

## 1. Scientific Story

- [ ] The paper has one clear primary research question.
- [ ] The Introduction explains why the problem matters.
- [ ] The research gap is explicit.
- [ ] The contributions describe what the group actually did.
- [ ] The title does not claim superiority or novelty without evidence.
- [ ] The Abstract contains context, gap/question, investigation, experimental setting, principal result, and significance.
- [ ] The Conclusion directly answers the research question.
- [ ] Limitations are stated explicitly.

## 2. Background and Literature

- [ ] Background contains only concepts needed to understand this paper.
- [ ] Related Work is organized around ideas/mechanisms rather than a list of paper summaries.
- [ ] The final part of Related Work identifies the unresolved question that motivates the project.
- [ ] Every cited paper has been read sufficiently to support the claim attached to it.
- [ ] Every reference has been manually verified (authors, title, venue, year, DOI/URL where applicable).
- [ ] No reference was accepted only because an LLM generated it.

## 3. Baseline vs. Student Contribution

- [ ] The published UnimNeuron baseline is described separately from the group's contribution.
- [ ] The paper makes clear what already existed before the course project.
- [ ] The exact modification, extension, new dataset study, or new analysis is identifiable.
- [ ] New parameters, state variables, triggers, or decision rules are defined.
- [ ] A reader could reproduce the modification from the paper plus the code.

## 4. Experimental Rigor

- [ ] Data/stream provenance is documented.
- [ ] Temporal order is preserved and documented.
- [ ] Preprocessing is described.
- [ ] The evaluation sequence is explicit (for example, test-then-train/prequential when applicable).
- [ ] Baseline and proposed variants see the same observations in the same order.
- [ ] Baselines are scientifically relevant and evaluated fairly.
- [ ] Metrics are defined and connected to the research question.
- [ ] Structural metrics (rules, complexity, feature relevance, operator behaviour, etc.) are included when relevant.
- [ ] Drift-specific metrics are included when relevant.
- [ ] Runtime/memory are measured under comparable conditions when efficiency is claimed.
- [ ] Hyperparameters and selection rules are reported.
- [ ] Random seeds and number of repetitions are reported when randomness matters.
- [ ] Statistical procedures are justified by the experimental design rather than added automatically.
- [ ] The repository/script/configuration can reproduce the principal figures and tables.

## 5. Results and Discussion

- [ ] Every major figure or table helps answer a research question, hypothesis, or methodological claim.
- [ ] Every figure/table is cited and interpreted in the text.
- [ ] Results describe what happened before the paper explains why it may have happened.
- [ ] Negative or unexpected results are reported when scientifically relevant.
- [ ] Trade-offs are discussed (performance, complexity, stability, interpretability, cost, recovery, etc.).
- [ ] Claims are no stronger than the evidence allows.
- [ ] Causal language is used only if the design supports causal inference.
- [ ] The Discussion connects results to model mechanisms and relevant literature.

## 6. Figures, Tables, Equations, and Formatting

- [ ] All axes have readable labels and units where applicable.
- [ ] Legends are readable in the final two-column PDF.
- [ ] Figures are exported from scripts; no notebook/terminal screenshots are used as scientific figures.
- [ ] Table values are generated from the actual experiment, not manually copied when automation is practical.
- [ ] Captions explain what is shown and the relevant experimental context.
- [ ] All symbols in equations are defined.
- [ ] Acronyms are defined at first use.
- [ ] No visible text beginning with `DELETE BEFORE SUBMISSION` remains.
- [ ] The template still uses `\documentclass[conference]{IEEEtran}`.
- [ ] No `geometry` package or custom margin/column override was added.
- [ ] The final page limit/submission rules match Moodle and, if applicable, the target venue.

## 7. AI-Assisted Work

- [ ] Any AI-generated factual claim has been independently checked.
- [ ] Any AI-generated code used in the project has been tested and understood.
- [ ] AI tools did not fabricate experimental results.
- [ ] AI-generated references or BibTeX were verified against authoritative bibliographic sources.
- [ ] The group complies with any AI disclosure rules stated in Moodle or by a target venue.

## 8. Oral Accountability

Every member can explain:

- [ ] the research question and why it matters;
- [ ] the baseline architecture relevant to the project;
- [ ] the group's modification or investigation;
- [ ] the evaluation protocol;
- [ ] the meaning of the principal metrics;
- [ ] the main figure and main table;
- [ ] at least one unexpected/negative result or limitation;
- [ ] the principal code path or algorithmic mechanism modified by the group;
- [ ] the conclusion and what evidence supports it.

## 9. Final Read-Through

- [ ] Reading only title + abstract + research question + captions + conclusion tells one coherent story.
- [ ] Every important claim has identifiable evidence.
- [ ] Terminology and notation are consistent across all sections.
- [ ] Spelling and grammar have been reviewed.
- [ ] The bibliography compiles and all citations resolve.
- [ ] The final PDF has been inspected visually for clipping, overlaps, unreadable figures, and broken tables.
- [ ] The submitted files are the intended final versions.

---

**Final question for the group:** If a reader disagrees with our conclusion, can they still understand exactly what we did, reproduce the experiment, inspect the evidence, and see why we reached that conclusion? If yes, the paper is doing scientific work.
