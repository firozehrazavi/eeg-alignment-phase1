# S01 recovery and EEG repeat experiment · 16 December 2026

[Open the single notebook at the verified revision](https://colab.research.google.com/github/firozehrazavi/eeg-alignment-phase1/blob/34ea46641e5235cb9e320cf1841f6c4e732e2a8b/notebooks/THINGS_EEG2_Raw_Alignment.ipynb)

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
