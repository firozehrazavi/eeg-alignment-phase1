# THINGS-EEG2 S01 development · 16 December 2026

**Decision** — Do not promote this configuration to a ten-subject test. No official test was opened. The new runs do not establish a three-way advantage or SOTA. [Executable Colab notebook](../notebooks/THINGS_EEG2_Raw_Alignment.ipynb) · [starting commit](https://github.com/firozehrazavi/eeg-alignment-phase1/commit/bf08da207199db7562f64a71efbf3674083db880)

Keep the visual combination as a replication candidate. It corrected 230 V8 misses and lost 84 previous hits with EI. With V8 the joint system lost eight hits and gained none versus EI_ET. Keep the direct retrieval checkpoint for reproducibility. No official model has been selected.

## Results

Single subject and seed 2026. The local CPU schedule used all 14,890 FIT rows, 32 shared visual epochs, then 16 matched epochs. ET ran independently for 48 epochs. Each final checkpoint is fixed. EI uses only EEG and images. ET uses only EEG and captions. EI_ET adds the two pair objectives on the same warm start. The two disjoint development galleries contain 820 and 830 queries. Percentages and MRR are query-weighted across galleries. Higher is better.

| Arm | Raw image Top-1 % | Image with V8 % | Direct caption Top-1 % | Caption MRR |
|---|---:|---:|---:|---:|
| V8 | – | 44.18 | – | – |
| EI | 38.79 | 53.03 | – | – |
| ET | – | – | 1.52 | 0.05118 |
| EI_ET | 39.15 | 53.27 | 2.91 | 0.08528 |
| additive | 39.21 | 53.15 | 2.85 | 0.08430 |
| midpoint | 38.55 | 52.48 | 2.67 | 0.08204 |
| shuffle_T | 39.03 | 52.79 | 2.91 | 0.08474 |
| shuffle_V | 39.21 | 53.21 | 2.91 | 0.08409 |
| joint | 39.15 | 52.79 | 2.91 | 0.08472 |

The V8 row is the historical trained local model alone. Every other entry in its column uses the same fixed arithmetic mean of raw and V8 image scores, with no coefficient search. Its original checkpoint was selected on the development concepts. The original image bank bears alignment_verified=False. An independent comparison matched all 820 archived direct-patch ranks, both archived DEV830 hit counts, all image IDs and source hashes. Re-encoding all 1,650 raw EEGs gave minimum cosine 0.9999998 with their cached counterparts. DEV830 image tensors were not regenerated from patches. This secondary comparison measures visual complementarity. It never changes the direct text output or primary gate.

- Joint minus EI_ET gives -0.00056 caption MRR, 95% paired interval [-0.00267, 0.00153]. Joint minus standalone ET gives +0.03354 [0.02468, 0.04287]. The latter comparison includes access to visual training, warmup and the interaction.
- With V8, EI minus V8 gives +8.85 pp [6.55, 11.15]. Joint minus V8 gives +8.61 pp [6.36, 10.91]. Joint minus the matched image-only system gives -0.24 pp [-0.67, 0.18].
- An isolated process with the exported EEG and text weights reproduced 1650/1650 direct reciprocal ranks with no image inputs. Among 1491 query captions unseen in FIT and unique in their gallery, joint MRR is 0.08327 versus 0.08349 for EI_ET. Candidates remain unchanged.

Intervals resample complete concepts within each gallery. The secondary image check uses 20,000 draws. The primary gate uses 10,000 draws and Bonferroni bounds across 12 differences. It requires a gain of at least 0.010 MRR over EI_ET, both panels positive, positive lower bounds against every caption control, an image lower bound above −1 pp versus EI and successful replay. The intervals condition on the galleries and one seed. Development reuse limits inference.

## Mechanism and correction

The 63-channel encoder combines 24 nonnegative mixtures, eight zero-sum spatial contrasts and learned sub-sample delays. InternViT layers 24, 28 and 32 supply visual targets. A caption predicts a layer-32 direction using four FIT-only folds that exclude matched concepts and duplicate text. The normalized guide is $s$, the image is $v$, the caption is $t$ and the EEG embedding is $e$. Let $P_a=aa^T$ and $d=\mathrm{unit}(v-P_s v)$. The training key is

$$k=\mathrm{unit}[t+v+(P_s-P_d)(t-v)].$$

This assigns the semantic coordinate to text and the orthogonal image residual to vision. The query sees only EEG. The objective adds $0.15 C(e,k)$ to the unchanged visual and direct text losses. $C$ is symmetric contrastive cross-entropy. Gradients flow through the embeddings with the axes held fixed at each step. Both shuffles modify only the directional correction within ten-exemplar concepts. The additive and midpoint controls test whether the operator adds value over simpler objectives.

In the first pass a query that also received the matched image gave mean FIT target cosine 0.4108, rising to 0.4508 with wrong same-concept EEG. The correction moved interaction to the key and restored the full direct loss weight. Matched versus wrong EEG now scores 0.6071 versus 0.2482 on FIT. Replacing only the caption guide within the concept gives 0.5971. The key is sensitive to EEG but much less sensitive to which caption supplied the guide. On development, joint minus midpoint reached +0.00268 MRR, but joint minus shuffled guide was -0.00001. The advantage over the midpoint cannot be attributed to correct text pairing. Initial joint MRR was 0.08519. The shared controls were reused byte-for-byte with confirmed loss and gradient equality.

## Comparison boundary

- [HiFuse Table S8](https://arxiv.org/pdf/2612.12650#page=16) reports 97.9% within and 35.6% inter for intermediate layers, versus 97.3% and 39.5% for the full model. [Code](https://github.com/feroooooo/HiFuse). The 200-way, 80-repeat evaluation differs from our four-repeat development task.
- [Unlabeled-session decoding](https://arxiv.org/pdf/2612.19514#page=6) reports 41.5% for its source initialization and 73.8% with session correction, occupancy and 48 refinement steps. The Colab LOSO mode reports model-only transfer separately from unlabeled centering. Neither was executed here. Historical channel normalization used each subject's full training partition. Upstream whitening scope is unresolved, preventing a claim of strict preprocessing independence.
- [MindAlign](https://arxiv.org/pdf/2605.24523) reports 54.1% image Top-1 and 11.8% text Top-1 at a separate configuration. [Its implementation](https://github.com/zexuan411/eeg_image_decoding/blob/main/train.py) uses EEG–image and image–text losses. [BrainCARVE](https://arxiv.org/abs/2612.03320) reports 73.75% image retrieval and evaluates generated captions separately. [RPA](https://arxiv.org/abs/2609.31698) and [SAMGA](https://github.com/LinJiang8/SAMGA) provide patch and layer references. No claim of method priority is made.
- The [archived H14 logs](https://github.com/firozehrazavi/eeg-alignment-phase1/blob/29a923d047a1aa9888bcb5fbdea887fef8c78183/results/results_within_v2.csv) give 14.15% and 15.45% 200-way caption Top-1 across 10 participants with image training alone and with the auxiliary pair loss. The latter reached 28.15% on images. No caption MRR or directional control was logged. These are historical metrics and separate from this execution.

## Reproduction

Choose local_cpu in the notebook to match the measured configuration. The larger GPU profile remains unmeasured. Keep subject 1 and seed 2026. Repeating Run all resumes interrupted training. The training profile retains the original objective metadata for exact checkpoint resumption. Current research targets are listed in the first notebook cell. The run manifest, per-query CSVs, bootstrap comparisons, training histories, isolated inference checks and checkpoint hashes remain in the results bundle. Raw inputs and private checkpoints are excluded from GitHub. Retain V8 and keep the official galleries sealed.
