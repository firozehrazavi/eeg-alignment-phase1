# Issue #10: bounded identity/leakage audit

2026-11-30. **BLOCKED_PROVENANCE**. Scope follows the
[audit-only override](https://github.com/firozehrazavi/eeg-alignment-phase1/issues/10#issuecomment-7269491491).
Current branch: `research/caption-quality-paired-cpu-20261122`, starting commit
`d4d8105f3779fb55cdc98786781a6a7a4482a7b5`. Earlier unfinished caption work is
preserved separately and uncommitted; existing modules/notebooks are unchanged.

## VERIFIED

- All 16 metadata/manifest checks passed on the locally retained Drive snapshots
  downloaded November 22. Original image catalog and `meta_v6` training filename,
  concept-path and sorted-row sequences agree for 16,540 rows. Caption IDs equal
  the BLIP training strings row for row.
- Declared caption-source hashes, baseline/manifest binding, recorded input-hash
  maps, source-code hashes, posterior-17 channel order and training-only filenames
  agree. The recorded checkpoint hash matches Issue #10's trusted value.
- Recorded fit/development split is exactly 14,886/1,654 with zero image overlap.

## Leakage and interpretation

Historical visual normalization includes development rows
(`phase1/historical_06b.py:244–247`). All 1,654 concepts span both partitions;
144 exact caption strings overlap, affecting **147 development rows**. This is
known-concept development retrieval. Caption normalization and residualizer fitting
use fit rows only (`phase1/trimodal_06b.py:372–377`).

Original 06b source documents intended image traversal, but saves tensor-only
chunks. Its notebook also opens test data; it was inspected, never executed.

## UNVERIFIED / BLOCKED

Missing independent evidence: EEG preprocessing stimulus/event-to-output-row IDs;
executed InternViT per-chunk row manifests tied to original JPEG hashes; and BLIP
generation image-ID records tied to caption rows. Each must bind actual output
artifact hashes. Matching metadata cannot substitute for these records.

EEG/features/checkpoint tensors were not rehashed; current Drive revisions were
not rechecked. Only training keys of metadata containers were selected. No
official-test tensors, GPU work or modeling changes occurred.

## Reproduction and tests

`python diagnostics/row_identity_audit.py --data-dir ../caption-data --output validation/issue10/NEW.json`

Focused suites `test_row_identity_audit.py` and `test_train_only_boundary.py`:
**9 CPU tests passed in 8.203 seconds**. The latter uses synthetic fixtures, not
research training. Full log and hashed audit evidence: `validation/issue10/`.
