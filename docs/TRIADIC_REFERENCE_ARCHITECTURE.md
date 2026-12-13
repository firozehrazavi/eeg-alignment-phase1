# Reference architecture: Triadic v2 + Confidence-Gated Adaptation

```mermaid
flowchart TD
 E[EEG] --> B[Frozen 06b EEG encoder]
 I[Image] --> V[InternViT-6B visual branch]
 T[Caption] --> X[Text features]
 B --> J[Asymmetric triadic semantic interaction]
 V --> J
 X --> J
 J --> D[Joint training: additive A vs multiplicative J]
 D -. distillation .-> C[Direct EEG-to-caption student]
 B --> C
 X --> C
 D --> R[Image retrieval residual head]
 B --> R
 V --> R
 R --> G[Proposed confidence-gated few-shot adaptation]
```

Reference design, not a claim of completed implementation. Training uses all three modalities; direct caption inference uses EEG and candidate text only, never image features. Restored 06b baseline: sub-01 200-way 80.5/96.5 Top-1/5 (user-reported; correspondence and protocol comparability pending). Existing A/J heads and direct caption retrieval are implemented; current restored frozen A/J experiment is an ablation, not a new architecture. Modality dropout, confidence-gated few-shot adaptation and residual fusion benefit remain unverified/proposed. Do not use paired target captions as query inputs. Freeze reference design; preserve checkpoints and use development-only model selection. Official test has been viewed; subsequent evaluations exploratory. No SOTA claim. See BASELINE_RECOVERY_2026-12-13.md. No training code changed by this commit.
