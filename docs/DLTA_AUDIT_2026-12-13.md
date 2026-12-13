# DLTA development audit — 2026-12-13

Evidence: user-supplied Colab outputs, not independently rerun. Subject 01, fit 14890, tune 820 (82 concepts), seed 3 for training. No new official test or holdout evaluation. Tune concepts influenced earlier V8 selection; all results exploratory. Image-free caption inference uses EEG and text gallery only.

## H14 semantic audit
| Metric | ET-only | PATA |
|---|---:|---:|
| Exact caption Top-1 (%) | 5.4878 | 5.3659 |
| Top-5 (%) | 14.1463 | 13.9024 |
| MRR | .11067985 | .10963448 |
| Concept hit Top-1 (%) | 17.0732 | 17.4390 |
| Concept hit Top-5 (%) | 34.1463 | 35.7317 |
| Concept hit MRR | .26564276 | .27128267 |
| Unique concept Top-1 (%) | 17.6829 | 17.0732 |
| Unique concept Top-5 (%) | 46.2195 | 47.1951 |
| Unique concept MRR | .31440684 | .31551498 |
| Native H14 top-1 cosine | .40829003 | .41084668 |

820 gallery rows, 786 distinct captions, 82 concepts. Duplicate query rate 7.8049%; other-caption cosine >= .95 rate 6.0976%. Within/between concept cosine .598516/.274453. Cosine is a proxy, not human relevance.

## Adapter audit (fit-only Ridge alpha 10)
| Source | Caption Top-1 (%) | Top-5 (%) | MRR | Concept Top-1 (%) | Concept MRR |
|---|---:|---:|---:|---:|---:|
| Pre mean patch 1280 | 6.9512 | 22.6829 | .15320726 | 28.4146 | .41418586 |
| Pre PCA1024 | 9.7561 | 25.4878 | .18338069 | 34.0244 | .46519045 |
| Post 1024 | 6.4634 | 18.6585 | .13614004 | 26.8293 | .38983973 |
| Frozen EEG | 1.2195 | 4.1463 | .03569396 | 4.8780 | .12420500 |

Pre PCA minus post MRR .04724065, exploratory concept-cluster bootstrap CI [.03312668,.06291518]. PCA retained variance .996626. Mean pooling and PCA/normalization confound causal claims about information loss.

## Linear transfer audit
EEG via Pre PCA MRR .04486883; direct Ridge .03569396. Pre vs post PCA delta .00383492 CI [.00043332,.00745319]; pre vs direct .00917487 CI [.00382619,.01466227]; oracle pre vs post PCA .04802641 CI [.03393804,.06400814]. Oracle uses images at evaluation; EEG route does not. Linear gain does not exceed trained H14 baseline.

## DLTA-v1: NO_GO
Frozen EEG and vision; trainable text LN + linear 1024x1024 and log scale (1050625 parameters). A ET-only; B post PCA IT+KD; C pre PCA IT+KD. 20 epochs, batch256, AdamW lr .0003, temperature2, IT weight1, KD .5, ET .5. Same initialization and batch order.
B-A MRR -.00846765 CI [-.01618183,-.00089040]; C-A -.00791227 CI [-.01863992,.00263638]; C-B .00055538 CI [-.00902426,.01030002]. Absolute arm metrics not included in supplied excerpt. 16.62 s.

## DLTA-EEG: NO_GO
Frozen EEG features, trainable LN+linear 1024 semantic head, native H14 text fixed. Fit-only Ridge pre-PCA image-to-text teacher. A ET NCE; B adds .5 EI NCE; C adds .5 KL on averaged ET/EI logits to normalized product of IT and TI teacher distributions (temperature2). 20 epochs, batch256, AdamW lr .0003, seed3.
| Arm | Best epoch | Caption Top-1 (%) | Top-5 (%) | MRR | Concept Top-1 (%) | Concept Top-5 (%) |
|---|---:|---:|---:|---:|---:|---:|
| A | 6 | 3.6585 | 10.7317 | .08962343 | 15.1220 | 31.5854 |
| B | 6 | 3.6585 | 12.4390 | .09078550 | 15.1220 | 32.3171 |
| C | 6 | 3.5366 | 10.9756 | .08772271 | 14.7561 | 30.1220 |

B-A .00116207 CI [-.00287496,.00510859]; C-A -.00190071 CI [-.00967505,.00627910]; C-B -.00306278 CI [-.01005901,.00418708]. 14.19 s. Frozen image Top-1 unchanged 44.268292% (820-way development, not official 200-way). Historical H14 best MRR .11067999 remains unbeaten. Stop these frozen-feature configurations; no demonstrated triadic advantage or SOTA. No inference that freezing is the proven cause.

## Artifact ledger
Under Drive eeg_results/v8_anchored_triadic/:
- semantic_audit_1797181240253677260.json
- adapter_semantic_audit_1797181435294629082.json
- v8_layer11_mean_patch.npy
- dlta_transfer_audit_1797181558121510040.json
- dlta_v1_1797181676213162964.json / .pt
- dlta_eeg_1797181788807792503.json / .pt

Paths reported by Colab; bytes not independently verified. This commit records evidence and methods, not executable notebook source or checkpoint bytes. Next: preserve exact source, review literature and design a justified EEG encoder experiment before GPU use.
