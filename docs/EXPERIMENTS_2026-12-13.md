# December 13 experimental record
User-reported Colab outputs, not independently reproduced. Subject sub-01, seed 3 for triadic experiments. Historical 06b seed 0 restored official 200-way: 80.5/96.5 Top1/5. Development gallery 1650 rows; backbone previously exposed to official training including development concepts. Not independent generalization or SOTA.
## Restored frozen A/J
A holdout image 70.7879/89.8788; caption 1.8788/8.2424 MRR .0602002. J image 70.6061/90.1212; caption 1.8182/7.9394 MRR .0580370. A gamma=0, J gamma=1.
## Fusion
Tune backbone 91.8182, A head 66.5455, J head 65.8788. Grid beta [0,.1,.25,.5,1], CSLS k [0,5,10], row standardized scores. Selected A beta=0 k=5 tune 92.9697. Holdout backbone 92.0, calibrated 93.2121/96.0606. No triadic contribution selected. CSLS uses batch query cohort; transductive. 
## Zero-init residual
Frozen backbone, trainable original 64d heads and zero-initialized linear up-projections into backbone space. Normalize base embeddings plus residual. Image NCE + .1 ET + .1 teacher + .1 KD + .1 squared residual penalty. AdamW 1e-4, weight decay 1e-4, batch256, 10 epochs. Tune initial 92.9697/96.1818, ET MRR .065596. Epoch8 92.1818, MRR .0716845. Selected epoch0; holdout 93.3333/96.3636, ET MRR .0602002. Different CSLS normalization from fusion run; no learned gain.
## Gradient diagnostic
8 warmup batches, 16 diagnostic batches on shared EEG/image projections; mean cosine .0505597, negative fraction 0. PCGrad not executed. Does not rule out conflict elsewhere.
## Semantic bridge
Same residual initialization and paired control, add .1 symmetric identity NCE on image-text projected cosine. Initial IT MRR .182165. Epoch9 control image 92.0, ET MRR .0717413, IT MRR .2558513; bridge 92.1212, ET MRR .0732905, IT MRR .2946466. Both selected epoch0 under no-image-degradation criterion. No holdout or official test in this run.
## Drive paths
eeg_results/triadic_restored_AB_1797172101
eeg_results/zero_init_residual_1797173899
eeg_results/semantic_bridge_1797174132
## Open issues
Actual notebook cells and binary checkpoints remain in Colab/Drive, not verified in repository. Restored runner reconstructed from successful patch; not independently rerun. Direct caption retrieval uses no image gallery, but exact-caption performance low. Rank64 vs 256 proposed, not executed. Official test previously viewed, future results exploratory. Do not compare 1650-way development against 200-way official test. No SOTA claim.
