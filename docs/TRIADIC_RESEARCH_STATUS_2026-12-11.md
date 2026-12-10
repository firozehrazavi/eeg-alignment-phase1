# Triadic EEG–Image–Text Research Status — 2026-12-11

## Scope

This note records the completed triadic experiments and the current evidence boundary for THINGS-EEG2. It is a status record, not a claim of benchmark superiority.

## Completed full runs

Both runs used sub-01, seed 3, 60 epochs, batch size 256, learning rate 1e-4, weight decay 1e-4, initialization from the historical 06b checkpoint, and a locked development holdout derived from the official training partition.

| Run | Architecture / arm | Tune Text MRR | Holdout Text MRR | Text Top-1 | Text Top-5 | Image Top-1 |
|---|---|---:|---:|---:|---:|---:|
| A full60 | triadic_v1 / A, gamma=0 | 0.053416 | **0.050184** | **1.515%** | **6.667%** | 26.061% |
| Routed V2-J | routed_triadic_v2 / J, gamma=1 | 0.052660 | 0.044749 | 1.152% | 5.455% | **26.364%** |

Output artifacts remain in Google Drive:
- `eeg_results/triadic_A_full60_sub01_seed3/`
- `eeg_results/triadic_v2_routed_J_sub01_seed3/`

Each run directory contains its best checkpoint, locked-development score file, results CSV, epoch log, and provenance record. These binary artifacts are intentionally not committed to this repository.

## Earlier triadic pilot (sub-01, seeds 0–2)

The short pilot favored arm A on Text MRR in all three seeds:
- A Text MRR: seed 0 = 0.028560; seed 1 = 0.026002; seed 2 = 0.026888.
- J Text MRR: seed 0 = 0.027840; seed 1 = 0.024533; seed 2 = 0.025445.

These were two-epoch internal development pilots, not official test results.

## Interpretation and limitations

1. Direct EEG-to-caption retrieval is implemented without requiring an image gallery at inference.
2. Arm A uses an additive teacher (EEG–text plus image–text) with KD; gamma=0 disables the third-order interaction term. It is not an image-free training condition.
3. Routed V2-J activates the gated third-order interaction term (gamma=1).
4. The completed full-run comparison above changes both the model family and arm; it does **not** isolate the causal effect of the third-order term.
5. The holdout metrics are internal development metrics from the official training partition. They must not be presented as official THINGS-EEG2 test performance or compared directly with the historical 06b 200-way Top-1 result (78.83%).
6. The attempted Routed V2-A run with gamma=0 was interrupted / not verified as completed. No result is reported for it.

## Next controlled experiment

Run Routed Triadic V2-A on sub-01, seed 3, using the same 60-epoch configuration as Routed V2-J, changing only arm J to A (gamma 1 to 0). Preserve the existing V2-J checkpoint and write to a new output directory. Compare Text MRR first, then Text Top-1/Top-5; treat a single-subject, single-seed result as preliminary.

## Reproducibility pointers

- Code branch: `research/triadic-v2-concept-20261208`
- Source restoration commit used in Colab: `2fba0da5668d12939b71029434b0f68a050c5173`
- Research-branch status commit: `0df1c7cabea8c531353212144f1d82394b63a516`
- Config and run provenance are preserved alongside the Drive artifacts listed above.
