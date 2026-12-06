# Research status — 7 December 2026

This note records the decisions and verification boundaries reached in the current research session. It is a status record, not a claim that the proposed experiments have completed.

## Research objective

Develop a genuinely joint EEG–Image–Text learning method on THINGS-EEG2, while preserving direct EEG-to-concept-text retrieval at inference time without requiring an image gallery. The existing 06b InternViT-6B system remains the historical baseline; its previously recorded within-subject 200-way standard Top-1 result is 78.83%. This is a baseline reference, not a result of the current tri-modal experiments.

## Decisions recorded in this session

1. Do not start another architecture-naming cycle. Continue refining and validating the current tri-modal line (TriMA-v2 was explicitly identified for correction); do not introduce a newly named architecture merely to describe incremental changes.
2. Keep the three modalities scientifically coupled during training. A solution that only trains separate EEG–image and EEG–text pairwise objectives is not sufficient evidence of genuine tri-modal interaction.
3. Preserve a direct EEG-to-concept-text retrieval path that does not consume image features or an image gallery at inference.
4. Use the actual THINGS-EEG2 concept labels as the text unit for the current evaluation plan (e.g. concept names such as “dog” or “car”). Do not treat generated BLIP captions as native dataset annotations or as independent ground-truth text.
5. Before any expensive GPU run, validate the RPA evaluation protocol, the data split/identity alignment, patch-feature availability, and strict compatibility with the historical 06b checkpoint.
6. The planned sequence is: protocol and data audit → checkpoint/feature validation → bounded patch pilot → only then the controlled tri-modal training experiment. No broad sweep is authorized by this status note.

## Data and infrastructure facts recorded

- The THINGS-EEG2 and EEG result directories were previously located in the user's Google Drive at `/content/drive/MyDrive/THINGS-EEG2` and `/content/drive/MyDrive/eeg_results`.
- A cached training array was observed at `/content/drive/MyDrive/eeg_results/cache/sub-01_train_z16.npy` (reported size approximately 496.87 MB).
- The previously inspected dataset package contains concept labels; sentence-level human captions are not native THINGS-EEG2 annotations.
- InternViT layer/patch feature extraction infrastructure has been discussed, including `patch_cache.py` and the `feat6_internvit6b.pt` cache. Their suitability for the exact current split and row ordering still requires explicit manifest-level validation.

These are observations from the working session, not a fresh checksum audit of the Drive files.

## Protocol items still requiring verification

- RPA's exact evaluation recipe and comparability conditions, including the reported 80-trial averaging, posterior 17-channel selection, and 0–700 ms time window. These values are audit targets, not yet certified settings for our run.
- Exact sample/image/concept identity alignment across EEG rows, image features, patch features, and concept-text features.
- Train/validation/locked-test disjointness and proof that no test-derived information enters fitting or model selection.
- Successful strict loading of the actual historical 06b checkpoint into the current model implementation.
- A successful bounded GPU pilot and its complete logs/metrics.

## Reporting rules

- Do not claim SOTA, improvement, statistical significance, successful checkpoint compatibility, or successful GPU execution until supported by recorded runs.
- Report standard Top-1 separately from CSLS scores, Top-5, and any trial-averaged protocol.
- Keep the 06b baseline and current tri-modal results in separate rows/tables with their exact evaluation protocols.
- The next experiment must have a stated hypothesis, matched control, fixed data split and compute budget, and a stop condition.

## Relevant working artifacts

The repository's existing Triadic v2 design and code are retained as historical implementation artifacts pending the current TriMA-v2/protocol audit:
- `docs/TRIADIC_V2_DESIGN.md`
- `phase1/triadic_v2.py`
- `phase1/triadic_experiment.py`

The Colab notebooks named during the session (`10_rpa_patch_pilot.ipynb` and `06c_checkpointed_06b_and_trimodal.ipynb`) were not available as local files in this GitHub update, so this commit does not claim to include or modify them.
