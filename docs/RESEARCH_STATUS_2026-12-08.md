# Research Status — 2026-12-08

## 1. Current Research Decision

The current primary experimental candidate is **JointAligner**.

Triadic v2 remains a previously developed architectural direction, but it is not the current primary candidate for the next controlled experiment.

No claim of SOTA performance or successful experimental validation is made at this stage.

## 2. JointAligner Architecture Audit

The reviewed implementation includes:

- Factorized low-rank three-way EEG–Image–Text interaction.
- A teacher mechanism combining image retrieval scores with a third-order interaction.
- A text residualizer that estimates the text component predictable from visual features.
- An independent EEG-to-Text student readout.
- Separate image-retrieval and text-retrieval evaluation paths.
- Duplicate-aware text retrieval metrics.
- Four experimental arms: A, B, C, and D.

The intended inference path for direct EEG-to-Text retrieval uses EEG features and a text gallery. An image gallery is not required at inference.

## 3. Critical Data Contract Issue

The current data implementation requires:

`text_unit == image_caption`

However, the research protocol identifies official THINGS-EEG2 concept labels as the primary semantic target.

These are not interchangeable.

The primary experiment must use concept-level semantic alignment with official concept labels.

Image-specific BLIP captions may be retained as a separate secondary task, with their generated-text provenance explicitly documented.

The data pipeline, positive grouping, contrastive objectives, and retrieval evaluation must be made consistent with the selected text unit.

Repeated concept IDs require multi-positive training and duplicate-aware evaluation. Identity-only positive matching is not sufficient for this setting.

## 4. Main Hypothesis

The central hypothesis is:

Text residual information that cannot be predicted from image features may provide additional semantic supervision to the EEG–Image teacher, and part of this information may transfer to an independent EEG-to-Text student.

This is a hypothesis, not an established result.

## 5. Required Controlled Comparison

The planned experimental arms are:

- **A:** Baseline image teacher without the joint residual-text contribution.
- **B:** Teacher with the actual residual-text contribution.
- **C:** Pseudo-random residual control.
- **D:** Concept-shuffled residual control.

The mechanism will be supported only if:

1. B improves over A.
2. B improves over C and D.
3. The independent EEG-to-Text student demonstrates improvement on held-out text retrieval.
4. The result is obtained without image features or an image gallery at inference.
5. The result is reproducible under identical splits, initialization policy, and training budget.

If these conditions are not satisfied, the residual semantic mechanism will not be considered experimentally validated.

## 6. Pre-GPU Validation Gates

The following work must be completed before a GPU pilot:

1. Correct the concept-label versus image-caption data contract.
2. Implement and test multi-positive concept-level objectives and evaluation.
3. Verify EEG, image, concept, and caption row alignment within the official training partition.
4. Verify the actual 06b checkpoint, preprocessing configuration, and compatibility.
5. Add CPU tests for repeated concept IDs, multi-positive loss, gradient isolation, control arms, inference without image inputs, and split provenance.
6. Confirm that official test data remain excluded from model selection.

## 7. Evidence Status as of December 8, 2026

| Item | Status |
|---|---|
| JointAligner source audit | Reviewed |
| Triadic v2 source audit | Reviewed |
| Concept-label data contract | Critical inconsistency identified |
| Multi-positive implementation | Not yet validated |
| New CPU validation suite | Not executed in this audit |
| Actual 06b checkpoint compatibility | Not yet verified |
| New GPU experiment | Not executed |
| New benchmark result | Not available |
| SemanticHead integration with the main training path | Not fully verified |
| Official test isolation | Must remain enforced |

No new accuracy result is reported in this status update.

## 8. Immediate Next Actions

The next implementation task is a focused correction of the concept-level data contract and multi-positive learning/evaluation.

After the CPU validation gates pass, conduct a small, budget-limited GPU pilot comparing A/B/C/D.

Do not scale training based only on teacher image retrieval performance. The independent EEG-to-Text result is a required outcome.

## 9. Research Integrity

This document records source-code audit findings, research decisions, unresolved implementation issues, and validation requirements.

It does not claim that new code has been implemented, tests have passed, GPU experiments have completed, or SOTA performance has been achieved.

The previous research status document dated December 7, 2026 remains unchanged.
