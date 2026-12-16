# S01 recovery and EEG repeat experiment · 16 December 2026

[Open the single notebook at the verified revision](https://colab.research.google.com/github/firozehrazavi/eeg-alignment-phase1/blob/40bea1b9b5751edbe1ad335eccc253288871ccbb/notebooks/THINGS_EEG2_Raw_Alignment.ipynb)

The default mode is read-only for all sources and trains zero epochs. Run all cells with Drive mounted. The private run lives directly under MyDrive, next to eeg_results. The backup can instead be supplied through ARCHIVE. The loader accepts the original 60 files only and checks every hash. Do not substitute the first-pass manifest. For independent evaluation use `verify_joint`. The two GPU options are opt-in, stop on an epoch boundary and resume from their own directories. Neither runs the previous eight-arm schedule.

## Verified recovery

- The original `THINGS_EEG2_S01_Results_20261216.zip` was 194,661,584 bytes. Its SHA-256 was `e841031f16b9c4c22aa7c4d3b7830ed186cf75577376fbdff3a3a5e0b0296100`. All 131 inventory entries matched.
- The recovered folder `within_s01_seed2026_local_cpu_8d9b1981a3aa` contains 60 verified files totaling 185,430,896 bytes. EI SHA-256 is `4e2df6edf5e71bfc97b4b537a7c02f6861ceb639e44491caab254838a2929f63`. All warm and final models loaded strictly. All original weight metadata was retained.
- The original S01 training EEG cache was reconstructed from the four recorded repeats. Its SHA-256 matched the archived Drive cache. No official test files were used. V8 uses the trained local patch output bank. Its recorded alignment flag is false. The loader checks the original checkpoint, bank, ordered IDs, encoder cosine, the 820 historical ranks and both sets of image counts. The minimum encoder cosine was 0.99999976.
- FIT has 14,890 examples. TUNE820 and DEV830 are separate, historical training-partition galleries. Historical preprocessing used train-wide z-scores and V8 used development feedback. These are exploratory checks on S01, with no ten-subject, LOSO or adaptation inference.
- Exact replay matched 4,950 per-query image results. EI scored 38.7879%, V8 scored 44.1818% and the fixed mean of scores reached 53.0303%. Against V8 there were 230 gains and 84 losses. The change was +8.8485 percentage points with a 95% concept-block interval of [6.5455, 11.1515]. The original archive's independent deployment check also passed for 11,550 caption ranks and 11,550 image decisions.

## Fixed matched experiment

Trial-level EI and V8 margins against the within-concept mean form two constraints on four repeats. A zero-sum unit vector in their nullspace selects opposing trial mixtures. The training-only caption condition chooses the harder side. In this first run the perturbation enters the raw sensor stream. Clean EEG anchor states are unchanged. The maximum numerical constraint error was 1.20e-7. The notebook gives the formulation, full controls and isolated inference path.

Seven new runs each used 12 epochs and the same 14,890 examples. The original EI weights were never retrained. The locked CPU experiment digest is `fb1a753fc37f5f59605f54880495ae4114678d061180c7b38588e5f5ab279c3a`. PyTorch 2.8.0+cpu, NumPy 2.3.5, four training threads and three inference threads were used.

| Arm | Native image Top-1 % | Retained image Top-1 % | Caption Top-1 % | Caption MRR |
|---|---:|---:|---:|---:|
| Pairwise | 49.76 | 53.94 | 3.09 | .077081 |
| Joint | 50.00 | 53.58 | 2.97 | .080714 |
| Shuffle image | 49.58 | 53.88 | 2.91 | .079976 |
| Shuffle text | 49.03 | 54.18 | 2.97 | .079099 |
| Blind trial direction | 49.70 | 53.82 | 3.15 | .082003 |
| Random side | 49.76 | 54.24 | 3.03 | .079301 |
| Remove text | 52.30 | 53.94 | — | — |

The retained score includes a fixed EI+V8 contribution. Caption scores allow exact duplicate strings as positives. Strict caption Top-1 was 2.6515% for joint. Isolated inference recovered all 1,650 joint ranks with zero score error using only EEG, the text gallery, the stripped checkpoint and inference code.

The result failed the fixed gates. MRR versus pairwise changed by +.003633 with a 95% paired interval of [-.000158, .007516]. The blind control was higher. Joint native image Top-1 was 2.3030 points below text removal, interval [-3.6970, -.9091]. There was no significant three-modal advantage. Stop scaling this setting. The independent legacy H14 log check reproduces 15.45% versus 14.15% caption Top-1 across ten subjects under the historical 200-way protocol. Neither number is comparable to these larger in-concept galleries.

Private additions are under MyDrive/S01_EI_V8_H14_20261216. Keep S01_controls_cpu.zip and S01_FIT_14890_trial_contrasts.pt private. Their digests and the original file inventory are embedded in the notebook. No raw recordings or checkpoints were published.

## Final refinement and decision

The first intervention left a clean EEG bypass in the two visual encoders. The follow-up applies the same signed change to the raw stream and the concatenated repeat embeddings before normalization. On FIT the resulting mean RMS displacement of the protected margins was 1.16e-8 in FP32 versus .0724 with shuffled images. This numerical property does not imply an improvement in retrieval. The shared clean baseline was verified by digest and reused unchanged. Only six changed runs were trained, each for 12 epochs. The refinement used development feedback and is exploratory.

| Arm | Native image Top-1 % | Retained image Top-1 % | Caption Top-1 % | Caption MRR |
|---|---:|---:|---:|---:|
| Pairwise | 49.76 | 53.94 | 3.09 | .077081 |
| Joint | 50.36 | 53.82 | 3.03 | .081555 |
| Shuffle image | 50.30 | 54.12 | 2.91 | .080186 |
| Shuffle text | 50.61 | 54.18 | 3.15 | .079915 |
| Blind trial direction | 50.61 | 53.70 | 3.21 | .083298 |
| Random side | 50.67 | 54.30 | 3.15 | .082066 |
| Remove text | 52.85 | 53.94 | — | — |

Each shuffle affects only one conditioning argument within the ten exemplars of the same concept. Original pairwise labels stay intact. The blind control uses caption-based view choice and a random centered direction independent of the image. It retains the standard image loss. All image queries above use EEG only and compare against an image gallery. Caption retrieval has a separate image-free path.

- The joint caption MRR gain against the clean pair was +.004474. Its unadjusted paired 95% interval was [.000677, .008287]. With five prespecified caption contrasts the simultaneous interval was [-.000554, .009668]. Against the blind control the point difference was -.001743. For the joint model the exact-row caption Top-1 was 2.8182%, with 3.0303% when identical captions count as correct.
- Native visual Top-1 versus no text changed by -2.485 points, simultaneous interval [-4.364, -.545]. The retained score changed by -.121 points, simultaneous interval [-1.030, .848]. The lower bound missed the predeclared -1 point margin. The retained score depends on historical pairwise anchors.
- All 1,650 caption ranks matched in a separate process with no images. The new caption_only mode was also tested in a directory containing only EEG, H14 text, an ordered caption list and stripped EEG/text weights. The first fixed query placed the reference at rank 12 of 820.
- Stop this mechanism. No official test opening, cross-subject launch, SOTA claim, or score-based selection of a control. Preservation of trial-level visual margins did not establish a specific semantic effect. The general benefit of noise augmentation remains a competing explanation.

Run identifier `f2b693f970bcd351b1dc6a9e3ffc455453e386232ebfe45912920bda4880a58b`. The revised private checkpoint archive is S01_full_stream_cpu.zip. Independent caption queries require H14_caption.pt and H14_TUNE820.json. Training also uses trial_EI_FIT.pt and trial_V8_FIT.pt. The notebook keeps CPU replay separate from optional GPU replication. Switching hardware or framework version can change exact floating-point ranks.

## Protocol references

- [HiFuse, Table S8](https://arxiv.org/abs/2612.12650) uses 200 test items and up to 80 repetitions. Its full model reports 97.3% within and 39.5% inter. The intermediate-only entry reports 97.9% and 35.6%. The [official code](https://github.com/feroooooo/HiFuse) provides distinct within/held-out configurations.
- [Cross-Subject Visual Brain Decoding, Table 2](https://arxiv.org/abs/2612.19514) distinguishes 41.5% source initialization from 73.8% after transductive access to an unlabeled test session and fixed gallery.
- [MindAlign](https://arxiv.org/abs/2605.24523) reports 54.1% within-subject image retrieval and 11.8% in the text-weight study. Its [implementation](https://github.com/zexuan411/eeg_image_decoding) uses distinct text targets and a 200-candidate gallery. [BrainCARVE](https://arxiv.org/abs/2612.03320) reports 73.75% cross-brain-modality EEG image retrieval in its protocol. Those endpoints do not establish a matched benchmark for this intervention.
