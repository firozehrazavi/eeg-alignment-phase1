# Research handover — 2026-12-14

Status: CONDITIONAL GO for WCTA; proposed, not implemented or validated. Preserve all existing code and checkpoints. No GPU running. Priority: direct EEG-to-caption without image access, genuine triadic learning, competitive image retrieval.

## Historical and development evidence
Numbers below are recorded session results, not independently reproduced in this commit. V8 S01 200-way image Top1 95.5%; four-subject mean 88.5%, not ten. 06b historical mean 78.8%; recovered S01 official 80.5%. Corrected 06b tune820 image Top1 92.9268%, MRR .9452315; frozen checkpoint exposure means this is not independent validation. V8 tune820 image Top1 44.2683%, MRR .5635812. Different galleries are not comparable.

| Experiment | Caption MRR | Decision |
|---|---:|---|
| V8 H14 ET-only | .11067985 | historical development reference |
| NeuroBind B / C | .0859181 / .0831677 | NO_GO |
| NCTA04R A / B / C / D | .0846962 / .0845982 / .0848385 / .0850108 | NO_GO |
| ConFu03 B / C / D | .1499806 / .1494295 / .1502494 | NO_GO |
| TSFR01 B / C / D | .1506768 / .1516307 / .1518880 | NO_GO |
| TIE01 A / B / C | .0472597 / .0748525 / .0465959 | preliminary gain only; below ET reference |
| TIE02 A / B / C / D | .1100326 / .1087722 / .1091214 / .1136007 | NO_GO |

NCTA initial run invalid: inherited frozen encoder; corrected run still failed. TIE shuffled control also shuffled at evaluation; not a clean causal control. Caption metrics and candidate galleries differ across experiments. No SOTA claim.

## Assets (Google Drive, not uploaded here)
Root: /content/drive/MyDrive/eeg_results/
- v6b_checkpointed_phase1/sub01_seed0_routec/baseline/within_route_c_sub-01_s0_best.pt
- v8_patch_pilot/within_sub-01_s0_local_e25_L11.pt
- v8_patch_pilot/parts/ (ViT-H/14 layer11 patch cache)
- cache/sub-01_train_z16.npy; cache/meta_v6.pt; cache/feat6_internvit6b.pt
- cache/captions_blip_large.json; cache/caption_ids_train_only.json (ordered strings)
- v8_anchored_triadic/text_h14_laion2b.npy
- v8_anchored_triadic/v8_layer11_mean_patch.npy
- v8_anchored_triadic/neurobind_v1_1797186139257117120.json
- v8_anchored_triadic/ncta04r_1797187876643377945.json
- v8_anchored_triadic/confu03_results.json
- v8_anchored_triadic/tsfr01_1797190948178920339/results.json
- v8_anchored_triadic/tie01/results.json
- v8_anchored_triadic/tie02_06b/results.json

## Independent GapGPT Astra proposal: WCTA
Within-Concept Centered Triadic Alignment. Preserve RPA-style visual anchor; frozen EEG/image/text representations projected to shared 128D fixed RMS scale. For each concept with ten exemplars, subtract each modality's concept mean. R(i,j,k) = sum_r(a_centered[i,r]*b_centered[j,r]*c_centered[k,r])/sqrt(128). Conditional score S = s_EI + s_ET + lambda*R. Rank correct EEG among ten same-concept EEG candidates for fixed image-caption pair. Train pairwise EI/ET/IT plus eta times conditional cross-entropy. Direct caption inference cosine(a,c), no image cache or image identifiers. Image inference anchor cosine plus beta*cosine(a,b). Centering yields zero marginal residual over each axis on the complete empirical product grid; not proof of useful learning.

Full proposed arms M0 visual anchor; M1 direct ET; M2 all pairwise; M3 conditional pairwise R=0; M4 nonlinear pairwise residual; M5 within-concept caption derangement only in R; M6 image derangement only in R; M7 correct R. Preserve all ordinary pairwise labels and identical training settings. Full proposal: 1404 fit / 50 validation / 200 sealed training concepts; official 200 test concepts separate; ten subjects, three head seeds, eligible anchor per subject. New audit concepts cannot be considered independent with historical exposed checkpoints. Strict train-only whitening/normalization may require pre-whitening data; historical preprocessing may access test distribution.

## Next session
First run a cheap S01 exploratory screen M3/M5/M6/M7 using compatible cached representations only after provenance and identity checks; no claim of independent generalization from historical anchors. M4 and other controls mandatory for final validation. Verify all ten exemplars per group, caption order, trainable parameters, finite gradients, nonzero residual and zero marginal means, shuffle affects only R, image-disconnected caption scores invariant. Do not open official test for exploratory selection. Full proposal gate: M7-M3 caption MRR >= .01 absolute with positive paired CI, outperform both shuffled controls and nonlinear pairwise, image noninferiority lower CI > -1pp; 90% mean image Top1 engineering milestone, not SOTA. RPA reported 95.4% under different protocol. Full ten-subject validation not promised in one hour.

Use GapGPT first if needed, reserve official Astra quota for debugging/audit. No new architecture before WCTA decision. No new GPU work or checkpoint modification in this documentation commit.
