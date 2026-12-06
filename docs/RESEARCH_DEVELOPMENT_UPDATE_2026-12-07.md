# Research development update — 7 December 2026

## Scope of the latest research review

The project has moved beyond the historical EEG-to-image baseline toward a joint EEG–Image–Text research direction on THINGS-EEG2. The latest review covered four candidate architecture lines at the design/code-audit level:

1. **DTT** — reviewed as a candidate tri-modal interaction design.
2. **PTTT** — reviewed as a candidate patch-/token-level tri-modal interaction design.
3. **CMTA v3** — reviewed as a candidate cross-modal alignment/fusion design.
4. **Triadic v2 (sample-routed multi-head)** — selected as the current implementation line for continued validation.

The existing **06b InternViT-6B** implementation remains the historical baseline, not one of the four new candidate designs.

## What is implemented versus what is under review

- The historical 06b baseline and its recorded evaluation artifacts remain the reproducible reference point.
- The current research/triadic-v2 branch contains the concrete Triadic v2 implementation, experiment runner, inference path, design note, configuration, and unit-test files.
- The other candidate names above document alternatives examined during the architecture review; this update does **not** claim that four complete, independently trained implementations exist.
- Triadic v2 is intended to train with EEG, image, and text interaction while retaining a direct EEG-to-text student path for image-free retrieval at inference.

## Current scientific status

The key hypothesis is that sample-conditioned multi-head third-order interaction can improve direct EEG-to-text/concept retrieval compared with matched pairwise-only training. This remains a hypothesis until tested on the real THINGS-EEG2 training partition with controlled comparisons.

No new tri-modal accuracy, SOTA result, statistical significance, successful full-data GPU run, or cross-subject generalization result is claimed in this update. The historical 06b result must be reported separately and only under its original evaluation protocol.

## Next validation gates

1. Verify the exact RPA comparison protocol before making any SOTA comparison.
2. Validate sample/image/concept identity alignment and train/validation/locked-test separation.
3. Verify strict loading of the actual historical 06b checkpoint.
4. Run CPU tests for the current branch and record the exact commit tested.
5. Only after these checks, run one bounded GPU pilot with matched controls: pairwise-only, full routed triadic interaction, shuffled image interaction, and no-distillation student.

Stop the run if checkpoint loading, identity alignment, split integrity, or numerical stability fails.

## Code and review links

- [Current Triadic v2 research branch](https://github.com/firozehrazavi/eeg-alignment-phase1/tree/research/triadic-v2)
- [Triadic v2 design and experimental requirements](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/docs/TRIADIC_V2_DESIGN.md)
- [Triadic v2 model implementation](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/phase1/triadic_v2.py)
- [Direct image-free EEG-to-caption inference](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/phase1/triadic_inference.py)
- [Dated research status and validation gates](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/docs/RESEARCH_STATUS_2026-12-07.md)

**Branch policy:** This progress note is published on main for supervisor visibility. The experimental implementation remains on research/triadic-v2; no branch merge or PR merge is performed by this update.
