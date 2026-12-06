# Research development timeline — November–December 2026

This timeline summarizes implementation and validation work recorded in the repository after establishing the historical 06b baseline. It is a development record, not a claim that every architecture has completed a matched full-data GPU comparison.

## Starting reference: 06b baseline

- The historical 06b InternViT-6B system remains the reference baseline.
- Its previously recorded within-subject 200-way Top-1 result is **78.83%** under the original evaluation protocol.
- New tri-modal experiments must be reported separately and compared under a clearly matched protocol.

## Development timeline

| Date | Recorded work | Evidence / interpretation |
|---|---|---|
| **9–20 November 2026** | Development of training, evaluation, audit, controlled-training, and validation notebooks; CPU diagnostics and training-only execution gates; checkpoint/resume support; validation-root-cause analysis. | Repository notebooks and audit/test files document this engineering and validation work. |
| **20 November 2026** | Real THINGS-EEG2 development-pilot work, including duplicate-aware caption handling, CPU evidence for A/B/C/D paths, and a consolidated Colab workflow. Direct image-free EEG-to-caption score parity was also recorded as a code-level check. | Development-pilot and CPU evidence; not a completed full-scale GPU comparison or a new SOTA result. |
| **21 November 2026** | Independent audit of the historical 06b path and correction of checkpointed Colab blockers. | Audit artifacts and the corresponding repository commit record this work. |
| **4 December 2026** | Development of the tri-modal aligner; tests for shared projections and gradient paths; bounded experiment runner; component-loss and interaction diagnostics; image-free EEG-to-caption inference; Colab pilot launcher and CPU integration tests. | Code and tests establish implementation and synthetic/CPU integration behavior, not real-data performance gains. |
| **5 December 2026** | Integration of the historical 06b checkpoint into the bounded triadic pilot; checks for exact backbone initialization, EEG input compatibility, and normalization provenance. | Commits document checkpoint-initialization and input-contract work. They do not alone prove a successful full GPU training run. |
| **6 December 2026** | Development of **Triadic v2** with sample-routed multi-head tri-modal scoring; experiment-runner integration; direct image-free inference; bounded T4 pilot configuration; end-to-end CPU training/inference tests. | The research/triadic-v2 branch contains the concrete implementation and tests. The experimental branch remains separate from main. |

## Current architecture review

Four architecture directions have been reviewed in the project:

1. **DTT** — tri-modal interaction direction.
2. **PTTT** — patch-/token-level tri-modal interaction direction.
3. **CMTA v3** — cross-modal alignment and adaptive fusion direction.
4. **Triadic v2** — sample-routed multi-head tri-modal interaction, currently selected as the main implementation line.

The review and code history should not be misread as four completed, independently trained models. The repository records implementation and audit work across multiple development lines; a matched empirical comparison of all four candidates has **not yet been completed**.

## Current status and next experimental step

- **Completed and recorded:** baseline establishment; multiple rounds of code development; notebook and CPU validation work; 06b checkpoint integration work; Triadic v2 implementation and image-free inference path.
- **Not yet established by the evidence summarized here:** a matched full-data GPU comparison of DTT, PTTT, CMTA v3, and Triadic v2; a new tri-modal accuracy result; statistical superiority; or an SOTA claim.
- **Next step:** consolidate existing implementations and audit outputs, verify data identity/split integrity and actual checkpoint loading, then run a controlled comparison with identical data partitions, training budgets, and evaluation protocol. Preserve the 06b baseline as the fixed reference.

## Repository evidence

- [Historical 06b baseline notebook](../notebooks/06b_internvit_sota.ipynb)
- [Real-data development pilot / CPU evidence commit](https://github.com/firozehrazavi/eeg-alignment-phase1/commit/bfd8a1465c)
- [Independent 06b audit commit](https://github.com/firozehrazavi/eeg-alignment-phase1/commit/120db89aa0)
- [Triadic aligner and CPU test development](https://github.com/firozehrazavi/eeg-alignment-phase1/commits/research/triadic-aligner-v1/)
- [Triadic v2 implementation branch](https://github.com/firozehrazavi/eeg-alignment-phase1/tree/research/triadic-v2)
- [Triadic v2 model](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/phase1/triadic_v2.py)
- [Triadic v2 Colab pilot notebook](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/research/triadic-v2/notebooks/07_triadic_pilot_colab.ipynb)

## Branch policy

This timeline is published on main for supervisor visibility. Experimental implementations remain on their research branches. This update does not merge any research branch or pull request into main.
