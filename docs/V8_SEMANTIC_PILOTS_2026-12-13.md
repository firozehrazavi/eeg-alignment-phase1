# V8 semantic pilots — 2026-12-13
Evidence: user-reported Colab outputs; binaries not independently inspected.
Historical visual-only 200-way top1 sub01–04: 95.5,91,87,80.5 (mean 88.5). Not a ten-subject or tri-modal SOTA result.
Development sub01: fit 14890, tune 820, holdout 830, concept disjoint; both development partitions previously used for V8 checkpoint selection. Seed 3. Official test not accessed in recent pilots.
Frozen image tune top1 44.268292%.
Caption MRR (multi-positive exact caption):
| Representation | ET-only | PATA |
|---|---:|---:|
| B32 | .09317 | .09997 |
| H14 | .11068 | .10963 |
| H14 PCA512 | .10202 | .10255 |
Rounded/reconstructed values from reported differences. All three PATA gain CIs include zero. PCA fit only, retained variance .988898456.
B32 PATA development holdout MRR .0833551 vs ET .0818122; weak exploratory gain.
Raw EEG semantic pilot A ET .05787065, B pairwise .06653542, C Gramian .06564023. C-B delta -.00089519 CI [-.01145761,.00907426]. NO_GO_GRAMIAN.
Transfer pilot A random ET .06518945, B V8 initialized ET .08143712, C transfer pairwise .08471385. B-A delta .01624767 CI [.00252732,.02968338]; C-B .00327673 CI [-.00730896,.01425830]. NO_GO_TRANSFER. Original encoder weights reported unchanged. Frozen image before/after 44.268292%.
Drive directory eeg_results/v8_anchored_triadic:
- pata_h14_controlled_1797179603533913673.json/.pt
- semantic_gramian_1797180296371688597.json/.pt
- semantic_transfer_1797180401442689638.json/.pt
- text_h14_laion2b.npy
No demonstrated incremental tri-modal benefit. Stop these configurations, not a proof of absence of EEG semantic information. Repeated tune selection and single seed limit inference. Next: audit caption relevance and candidate construction; verify comparable literature protocols. No further GPU training until audit. This document is a results ledger, not executable code or independent verification.
