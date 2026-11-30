# One low-cost EEG–Image–Text route: patch–phrase CPU implementation

**2026-11-30 status: CPU_IMPLEMENTED / GPU_NOT_AUTHORIZED / NOT_A_SOTA_RESULT.**

## What was actually delivered

- \`phase1/patch_phrase.py\`: a small add-on to the **unchanged historical 06b \`Aligner\`**, initialized from the independently pinned 06b \`state_dict\` by the caller. The backbone stays frozen and in eval mode; the rank-64 EEG residual adapter is zero-initialized at its output so the 06b EEG→Image score is unchanged at initialization.
- \`tests/test_patch_phrase.py\`: 12 synthetic CPU tests with gradients, no-image EEG→caption inference, identity-duplicate handling, row-shape/mask guards, 06b score retention and a single cached EEG forward per training batch.
- Direct EEG→Caption here means **ranking a supplied text-caption gallery**, not free-form caption generation. Neither image pixels, image embeddings, image encoder nor image gallery are inputs to \`text_scores\`.
- Two matched-capacity arms use **the same class/weights**: \`mode='pairwise'\` yields independent EEG-conditioned patch and phrase evidence; \`mode='triadic'\` uses an explicit multiplicative EEG×attended-patch×attended-phrase score. No claim of scientific novelty or accuracy improvement has been made.

## CPU-only reproduction

\`\`\`bash
python -m unittest discover -s tests -p 'test_patch_phrase.py' -v
\`\`\`

Observed on Python 3 with PyTorch **2.10.0+cpu**: **12 tests passed**. GitHub file blob hashes must match this record before reusing tests: \`patch_phrase.py\` \`fa247408b33288387e1ddf8f5b35f44f27cba89e\`; \`test_patch_phrase.py\` \`1652f0aefaefcff5fc0d88a7ea7ee46aaad06996\`.

## Resource and data contracts

1. **Preserve 06b.** Do not overwrite any historical Checkpoint or official-test asset. Trusted sub-01 checkpoint SHA256: \`18c7ca1cd1299fc0cb30f10fd65cd0328a54a40add5061d98f79385ba5b7479e\`. Strictly load a plain \`Aligner.state_dict\`; the patch–phrase module does not download or initialize a replacement 6B teacher.
2. **Blocked provenance:** Issue #10 shows 16/16 metadata checks and the official EEG row order, but no executed stimulus-ID manifest tied to the historical EEG cache, InternViT feature chunks, or the per-image BLIP run. Current signed cache tensors were not rehashed. **No real-data training until this is resolved or an explicit limited-evidence exploratory protocol is approved and labeled as such.** Do not manufacture retrospective per-row hashes.
3. **Spatial teacher is NOT a global CLIP vector:** original 06b keeps cached mean-pooled InternViT outputs for image retention. For the new path, extract train-only **spatial patches** from the previously pinned *smaller* shared OpenCLIP ViT-B/32 and encode deterministic **meaningful caption phrases** using its paired text tower. These features have not yet been extracted; raw visual patch tokens are not automatically in CLIP text space. Require \`image_ID/JPEG_SHA256 -> patch tensor row\`, \`caption/image_ID -> phrase row\`, preprocessing version/model hash/patch layer, and fit/development indices in a manifest created **at extraction time**. Do not load official test images in training/preprocessing.
4. **Storage:** 16,540 images × 49 patches × 768 dimensions × 2 bytes ≈ **1.24 GB** for float16 spatial patch cache if that specific token geometry is used. Actual width/token count must be measured from the pinned model before any extraction. Store on Google Drive, not the user's nearly full Windows C drive. No local 6B model download, no paid API.
5. **Leakage:** historical 06b target standardizer includes 1,654 development image rows. The 14,886/1,654 split is by image within every known concept (not an unseen-concept test), with 147 development rows sharing exact caption strings with fit data. Preserve this fact in any exploratory report. A publishable new comparison needs an independently fit-only normalization and *retrained matched 06b baseline*, not merely transform the existing 06b checkpoint under changed statistics.
6. **No image gallery at text inference:** scoring requires candidate caption embeddings, by design. Caption duplication uses exact-text multi-positive identities. Candidate captions must not be conditioned on held-out test images using an image-side model at inference.

## Only allowed next experiment — after provenance and extraction approval

- Sub-01, seed 0, fixed optimizer/schedule, two arms only, same exact pretrained 06b initialization and training images: matched pairwise vs triadic. Caption-shuffle same-concept negative control belongs in the locked evaluation plan, not a hyperparameter sweep.
- Primary: image-free EEG→**exact caption-string** Top-1/Top-5 with duplicate-aware gallery, and paired bootstrap 95% CI of triadic minus pairwise. Secondary in the exploratory stage: EEG→Image on the SAME internal development split and normalization as the control. **Official 200-way/10-subject test remains locked** until the final protocol and model selection are frozen.
- Predeclared **exploratory GO** on the 1,654-image known-concept development: caption Top-1 ≥ 4%; lower 95% paired CI for triadic–pairwise > 0; EEG→Image loss ≤ 1 percentage point relative to an actually comparable baseline. Otherwise stop. This is not a guarantee or official test result.
- Max 60 epochs per arm and aggregate 1 GPU-hour **ceiling** only after the CPU/data gates, with checkpoint resume and early-stop. No GPU has been used for this module.

**Literature novelty boundary:** MindAlign already learns EEG/Image/Text (2026); BrainFLORA already produces captions (2025); RPA (2026) reports gains from spatial image tokens; DTHA already uses complementary visual teachers. A matched-capacity ablation must show added causal benefit from EEG-conditioned three-way patch–phrase interaction before any novel-method claim.
