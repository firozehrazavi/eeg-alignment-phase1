# CPU-only guarded patch–phrase module — NOT a real-data result

Branch from the verified Codex audit branch `research/caption-quality-paired-cpu-20261122`. Original 06b baseline and all prior artifacts are unchanged; the new branch only adds a small module, synthetic CPU tests, and this document.

## What is implemented

- Frozen original `06b` EEG→InternViT image retrieval: `image_scores()` uses only frozen historical EEG and image encoders, and never the new adapter. The optimizer cannot change it.
- Direct EEG→caption retrieval: `text_scores(eeg, candidate_caption_vectors)` has **no image arguments**, image gallery, image encoder, or fallback.
- Shared-capacity pairwise vs triadic training heads: both use EEG-conditioned attention over TRAIN-only frozen image patch vectors and deterministic text phrase vectors. The triadic arm adds a truly non-additive elementwise EEG × attended patch × attended phrase term, with gradients reaching the EEG residual adapter.
- Duplicate-caption-aware text contrastive loss: all exact duplicate caption strings are positive matches. The image grounding loss uses image IDs, not caption IDs.
- This is **candidate-caption retrieval**, not arbitrary free-text generation.

## Reproduce CPU-only contract tests

```bash
python -m unittest discover -s tests -p 'test_patch_phrase_guarded.py' -v
```

On a CPU-only local test environment, these same tests reported **10 passed in 0.897 s** using PyTorch 2.10.0+cpu. These are *synthetic unit tests*; they are not EEG dataset evaluations. No GPU or official test tensors were opened.

## Explicit data & scientific blockers

The parent branch's `PROVENANCE_AUDIT.md` and `validation/issue10/provenance_audit.json` report `BLOCKED_PROVENANCE`. Official THINGS-EEG2 row mapping and source code order-preservation exist, but actual executed and versioned EEG/JPEG/InternViT/BLIP row-level cache identities are still not independently established. 147 development rows share exact captions with fit rows. Historical image normalization used the 1,654 development images.

**This branch does not** generate image patch vectors, generate phrase vectors, claim existing pooled InternViT vectors contain patches, or assume OpenCLIP visual patch tokens automatically live in a compatible text space. It does not load any real data or train any model. Before GPU: verify source-to-cache identities or declare historical uncertainty explicitly; regenerate *new* TRAIN-only keyed patch/phrase features from a pinned frozen visual/text model if source identity is unresolved, with hashes recorded at extraction time; use fit-only normalizers and truly unseen-concept dev where practical.

## One bounded next experiment after the gate

Fixed subject-01 / seed-0 split and equal trainable model capacity, same optimizer and cache, compare `triadic=False` against `triadic=True`, including wrong-caption control, paired exact-caption Top-1 confidence intervals and image-score retention. Do not compare 1,654-way training-partition development accuracy to RPA's official 200-way metric. No architecture novelty or SOTA assertion without literature and empirical evidence.

**Go/no-go:** A real training command and checkpoint are deliberately **not** included. The appropriate next engineering step is a source-keyed TRAIN-only patch/phrase data adapter, not another speculative notebook or GPU sweep.
