# Triadic v2: sample-routed multi-head interaction

## Research hypothesis

A single elementwise EEG-image product is a restrictive third-order interaction. The v2 scorer factorizes the EEG-image-caption tensor into multiple low-rank heads and predicts head weights from each paired EEG-image query. The routing is sample-conditioned, so different EEG-image pairs can emphasize different semantic factors.

For head h and query i, the third-order score against caption j is

\[
T_{ij}=\sum_h \pi_{ih}\sum_r
(a_{ihr}b_{ihr})c_{jhr},
\qquad \pi_i=\operatorname{softmax}(g(a_i,b_i)).
\]

The teacher also retains EEG-caption and image-caption pairwise terms. A separate EEG-caption student is image-free and is intended for deployment; it can be trained with direct contrastive supervision and teacher-to-student distillation.

## Why this is a testable architectural change

- Multi-head low-rank factorization replaces one fixed Hadamard interaction.
- Query-conditioned routing gives the third-order term sample-dependent head weights.
- The teacher explicitly includes all three modalities.
- The student inference signature accepts EEG and text only.
- A permutation control can test whether correct EEG-image pairing matters.

## Required experimental comparisons

Use the existing concept-disjoint fit/tune/locked-development split and the same frozen InternViT/text features. Compare the existing 06b initialization and the v1 scorer against v2 with matched optimizer, data, candidate gallery, seeds, and training budget. Include: pairwise-only (gamma=0), full routed triadic, shuffled-image interaction, and no-distillation student. Select checkpoints on tune EEG-to-caption MRR and report the locked development holdout once.

## Claims not yet established

This module is a research hypothesis, not a measured improvement. No accuracy, SOTA, statistical significance, or generalization claim is made until the code is executed on the real THINGS-EEG2 training partition. The v2 scorer is wired into `phase1/triadic_experiment.py` and `phase1/triadic_inference.py`. Select it with `architecture: routed_triadic_v2` in `configs/triadic_v2_pilot_t4.json`. The configuration is a bounded within-subject feasibility pilot, not an SOTA benchmark.
