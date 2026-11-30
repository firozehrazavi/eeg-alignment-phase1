# Guarded EEG–patch–phrase — corrected CPU implementation, no GPU

**Status:** proof-of-code only; no THINGS-EEG2 training/evaluation. Preserves original 06b checkpoint, signed audit artifacts and previous results. Changes are confined to Draft PR #12, branched from the existing Codex provenance audit.

## Two fixed architecture defects

1. **Real, bounded EEG→image learnability:** `image_scores()` is the immutable frozen original 06b readout. `image_scores_updated(eeg, visual_layers, image_patches)` uses **the same trainable EEG residual as the caption route**, plus a zero-initialized visual residual applied to mean-pooled *source-keyed* patch features. At initialization it agrees numerically/exactly with the original 06b score in synthetic CPU tests; after an optimizer step the updated image score can change, while the historical readout stays fixed. This does **not** mean it will improve retrieval in real data.
2. **Explicit spatial-patch/text-span pairs:** `grounding_scores()` now forms a candidate-wise patch × phrase compatibility matrix `C[k,p,q]`, a separate EEG-conditioned term `N[b,k,p,q]`, and uses logsumexp across the **same** valid (patch, phrase) pairs minus the EEG-free partition term. `triadic=False` omits this term with identical trainable parameter count. These image-level weak labels do **not** establish that learned attention maps correspond to real image regions or meaningful text phrases; that is a scientific hypothesis needing localization and shuffle controls.

**Additional objective:** `loss_terms()` now requires `visual_layers` and includes direct EEG→candidate-caption loss (duplicate-caption aware), trainable EEG→image loss, weighted triadic grounding, and an anchor score-retention penalty against frozen 06b. The direct `text_scores(eeg, caption_vectors)` API receives **no image**; this is candidate-Caption retrieval, not free-form text generation.

## CPU tests actually executed

```bash
python -m unittest discover -s tests -p 'test_patch_phrase_guarded.py' -v
```

The locally mirrored corrected module and the same 13-test suite passed **13/13 tests in ~0.8 seconds**, PyTorch 2.10.0+cpu, on 2026-11-30. The 13 tests cover frozen 06b invariance through SGD, zero-initialized updated image score, a nonzero visual-delta gradient and change after SGD, direct caption gradients, explicit patch/phrase perturbation interaction, duplicate caption positives, mask and shape rejection, and image-free text inference. **This is not a GitHub Actions CI run and not a real THINGS-EEG2 accuracy result.** Tests should also be executed from the checked-out PR #12 branch before the first data run.

## Data gates (NOT cleared)

- Earlier `PROVENANCE_AUDIT.md` remains `BLOCKED_PROVENANCE`: historical cached EEG, InternViT and BLIP row identities were not independently tied to executed per-row extraction logs. Official image sequence and order-preserving source code are documented but not equivalent to immutable execution provenance.
- **No** actual source-keyed OpenCLIP spatial patch cache, deterministic phrase/span embeddings or extraction code has been produced by this PR. Raw ViT patch states must be learned/projected; they are not guaranteed to inhabit the globally CLIP-aligned text space.
- 147 development EEG/image rows share exact captions with fitting rows; all 1,654 development concepts are known in fitting. Historical image normalization included these development image rows. This is a **known-concept diagnostic**; don't call it unseen-concept zero-shot.
- **No real-data train command, new notebook, GPU use, model selection on official test data, SOTA claim or scientific novelty validation.**

## Single next engineering deliverable

Create a **TRAIN-only source-keyed** visual/text feature extractor/loader using ONE frozen pinned OpenCLIP variant (do not run InternViT-6B again), with per-image JPEG SHA256, caption SHA256, original stimulus row ID, encoder revision/hash and split role recorded **during** extraction. Start with only 4 known train images on CPU to validate input/embedding shape and identities; no GPU until traceability and input matching have been signed. Then run exactly one fixed-seed matched-capacity pairwise (`triadic=False`) vs triadic (`triadic=True`) controlled comparison on sub-01, with locked protocol, matched wrong/zero EEG and swapped-caption controls, exact-caption duplicate-aware Top-1 and paired CIs. Only trusted official 200-way/ten-subject evaluation may establish comparable SOTA.
