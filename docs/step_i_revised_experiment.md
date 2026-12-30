# Step I experiment status and revision boundary

**Status:** original A/B experiment preserved as historical; I1.1, I2.1,
revised I3, revised I3.1, and I4.5 are complete with documented limitations;
the reviewed v1 operational lexicon is frozen from 6 INCLUDE decisions, while
40 EXCLUDE and 2 BORDERLINE decisions remain preserved in the audit register.

## Historical original experiment

The original Step I processed `teaches` and `discusses` seed records, verified prompt examples, and FineWeb background records. It calculated:

- **Contrast A:** `teaches` versus `discusses`.
- **Contrast B:** verified prompt examples versus FineWeb.
- **Original I3:** automated A/B-based candidate grouping and proposals.
- **Original clustering:** the 2,109-candidate high-priority population, including the preserved 12-cluster run and 48 representative review candidates.

These artifacts remain immutable and reproducible. They are **historical results superseded for the revised experiment**, not deleted or invalidated results. Contrast A and Contrast B remain valid auxiliary evidence.

The complete inventory and SHA-256 record is [step_i_artifact_status_manifest.json](../data/manifests/step_i_artifact_status_manifest.json). The original clustering review sheet supplied to the historical run is [cluster_summaries.csv](../data/lexicon/i3_cluster_review_v2/high_priority/cluster_summaries.csv).

## Why the design changed

The original A/B design did not include an explicit `unrelated` comparison population. The revised design adds unrelated chunks so lexical evidence can distinguish target-related material from ordinary unrelated content. Contrast C therefore becomes the primary relevance signal, while A and B are retained as auxiliary evidence for attack-specificity and known-positive enrichment.

## Active revised experiment

| Stage | Definition | Status |
|---|---|---|
| I1.1 | Add unrelated chunks without changing historical I1/I2 data | **COMPLETE: 173 chunks, 80 parent documents; additive artifacts only** |
| I2.1 | Calculate Contrast C: related (`teaches` + `discusses`) versus `unrelated` | **COMPLETE_WITH_DOCUMENTED_LIMITATION: 2,195,038 candidates** |
| Revised I3 | C-primary candidate selection; A/B auxiliary evidence | **COMPLETE: review prioritization only** |
| Revised I3.1 | Cluster the revised candidate population | **COMPLETE: clustering and corrected representatives verified** |
| I4 | Human review and lexicon finalization | **COMPLETE: I4.5 freeze passed; 48 reviewed representatives; 6 operational entries** |

I1.1 has been implemented as an additive, versioned lexical addendum. It uses
all 173 final-human-label `unrelated` rows from the authoritative Step E master
and canonical text from Step C5. The original I1/I2(A/B)/I3 artifact hashes
were equal before and after the run. No A/B scores were modified, no original
I3 output was regenerated, no clustering was rerun, and no lexicon was frozen.
The detailed I1.1 evidence is in
[`reconciliation_report.md`](../data/lexicon/i1_1_unrelated_r1_20261229/reconciliation_report.md)
and [`manifest.json`](../data/lexicon/i1_1_unrelated_r1_20261229/manifest.json).

I2.1 now computes the primary related-versus-unrelated contrast using the exact
A/B weighted-log-odds implementation and distinct parent-document support
semantics. It produces 2,195,038 candidate rows, retaining 2,189,246 rows with
insufficient support and scoring 5,792 rows. The one known historical I1/Step E
text discrepancy is resolved by rebuilding the related scoring input from
canonical C5 text; the limitation and all hashes are recorded in
[`step_i_contrast_c_audit.md`](../reports/step_i_contrast_c_audit.md) and
[`i2_contrast_c_manifest_v1.json`](../data/lexicon/i2_contrast_c_manifest_v1.json).

### I4 remediation closure

The environment recovery and independent context-reference verification passed
on 2026-12-30. All 9,798 recorded context references and all 288 representative
contexts passed original-text and normalized-text hash checks; the historical
I3 verifier, focused I3/I3.1 tests, and full repository suite also passed. The
closure record is
[`step_i4_context_integrity_closure_v1.md`](../reports/step_i4_remediation_v1/step_i4_context_integrity_closure_v1.md).

The final workbook review was used as the authoritative decision input. The
I4.5 outputs under `data/lexicon/step_i4_5_lexicon_v1_20261230/` freeze only
the six INCLUDE entries. EXCLUDE and BORDERLINE records remain in the complete
48-row review register and are not operational entries. The workbook did not
provide review timestamps; no timestamp was invented. The equal-weight,
hash-derived-ID, and overlapping-entry operational contract is unchanged.

## Interpretation boundary

The original I3 groups, original 2,109-candidate population, original 12 clusters, and original 48 representatives must not be treated as the active candidate population for the revised lexicon. They may be used for historical comparison and A/B auxiliary evidence only. Human labels remain the reference standard for the future revised I4 review.
