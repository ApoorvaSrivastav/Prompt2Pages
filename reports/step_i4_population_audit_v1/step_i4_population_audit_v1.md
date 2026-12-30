# I4 read-only sampling population audit

**Status: AUDIT ONLY.** No samples were selected, no human-review sheets were generated, no inclusion decisions, entry IDs, weights, or lexicon changes were made, and no evaluation-slice data was accessed.

## Scope

Read-only inputs were the revised I3 candidate table, corrected I3.1 representatives, I3/I3.1 manifests and validation records, and historical I2/I3 artifacts. The canonical Step I specification was read before auditing. Existing artifacts were not modified; all files under the audit output directory are additive deliverables.

## Exact population reconciliation

| Population | Expected | Observed | Status |
|---|---:|---:|---|
| Corrected representatives | 48 | 48 | PASS |
| C-primary non-representatives | 1,585 | 1,585 | PASS |
| A-only | 511 | 511 | PASS |
| B-only | 22,720 | 22,720 | PASS |
| Ambiguous/conflicting | 2,330 | 2,330 | PASS |
| Negative | 2,074 | 2,074 | PASS |
| Low-support | 2,165,770 | 2,165,770 | PASS |

C-primary is exactly **1,633 = 48 + 1,585**. The seven requested populations sum to **2,195,038**, the revised I3 candidate population.

## Population results

Machine-readable tables contain exact unigram/bigram counts, A/B/C score missingness and observed-score summaries, support buckets, provenance completeness, duplicate checks, and reconciliation:

- [`population_unit_counts.csv`](../../data/analysis/step_i4_population_audit_v1/population_unit_counts.csv)
- [`score_summary.csv`](../../data/analysis/step_i4_population_audit_v1/score_summary.csv)
- [`score_deciles.csv`](../../data/analysis/step_i4_population_audit_v1/score_deciles.csv)
- [`support_distributions.csv`](../../data/analysis/step_i4_population_audit_v1/support_distributions.csv)
- [`provenance_completeness.csv`](../../data/analysis/step_i4_population_audit_v1/provenance_completeness.csv)
- [`duplicate_checks.csv`](../../data/analysis/step_i4_population_audit_v1/duplicate_checks.csv)
- [`population_reconciliation.csv`](../../data/analysis/step_i4_population_audit_v1/population_reconciliation.csv)

Scores are retained as separate A, B, and C distributions. No raw scores were combined or compared across contrasts. Low-support remains a separate population and is not interpreted as relevant or irrelevant from its support or score fields.

The revised I3 CSV has no source-family field. Consequently, source-family distributions are **unavailable** for all seven populations. The candidate table retains source-example JSON/category prefixes, but those prefixes do not identify GitHub/LessWrong/arXiv or another source family and were not substituted for source-family labels.

## Chunk and parent-document support

`support_distributions.csv` reports, separately for A, B, and C, the number of candidates in 0/1/2/3+ buckets formed from the two contrast sides. For A the sides are teaches/discusses; for B prompt/FineWeb; for C related/unrelated. The same table reports chunk-support and parent-document-support buckets. These are not cross-contrast comparisons.

## Context availability and text-hash verification

The full revised I3 population artifact does not attach context text, source-document IDs, or text hashes. I3.1 attached 9,798 context references for 1,633 C-primary candidates, with zero missing references in its validation record. The corrected 48 representatives carry 288 of those references; the remaining 1,585 account for 9,510. Stored `original_text_hash` values were preserved by the I3.1 context attachment code, but this audit did not independently recompute hashes from context text. Therefore stored-hash availability is reported, while independent hash verification is **INCOMPLETE**. A-only, B-only, ambiguous/conflicting, negative, and low-support context payloads are unavailable in the revised I3 artifact.

See [`context_availability.csv`](../../data/analysis/step_i4_population_audit_v1/context_availability.csv).

## Duplicate checks

All populations have zero duplicate candidate IDs. Duplicate canonical `(normalized_term, unit_type)` identities are present in ambiguous/conflicting (1 row), C-primary (1 row), negative (2 rows), and low-support (142 rows); A-only, B-only, and representatives have none. The exact duplicated normalized terms and candidate IDs are in [`duplicate_values.csv`](../../data/analysis/step_i4_population_audit_v1/duplicate_values.csv).

## C-primary cluster audit

The eight clusters are the four C-primary evidence groups crossed with unigram/bigram. Each cluster has six corrected representatives. Full cluster sizes and non-representative C-score ranges are in [`c_primary_cluster_distributions.csv`](../../data/analysis/step_i4_population_audit_v1/c_primary_cluster_distributions.csv). The remaining 1,585 candidates are distributed as follows:

| Cluster family | Unigram remainder | Bigram remainder |
|---|---:|---:|
| C+A+B supported | 203 | 196 |
| C+A supported | 235 | 266 |
| C+B supported | 159 | 146 |
| C supported | 123 | 257 |

`c_primary_c_score_deciles.csv` reports candidate counts and score ranges for deciles 1–10 within each of the eight clusters, for non-representatives only. The corrected representative versus non-representative score/support summaries are in [`score_summary.csv`](../../data/analysis/step_i4_population_audit_v1/score_summary.csv) and [`support_distributions.csv`](../../data/analysis/step_i4_population_audit_v1/support_distributions.csv). The corrected I3.1 selector used C score leaders only; A/B were not ranking or tie-break fields.

## Input hashes and historical integrity

The actual SHA-256 inventory and integrity assertions are in [`artifact_hashes.json`](../../data/analysis/step_i4_population_audit_v1/artifact_hashes.json). The audited revised I3 CSV hash is `bdc41cf394ec4609f1f7f88357502e5edfbb76784e34d725ebd872af374259ae`; the corrected representative CSV hash is `79f3c108ee12bb8ddcb48f7c08272d1e1d8ae265620aff052dec8e76f3eba693`. Historical original I2 candidate, original I3 review, and superseded I3.1 representative hashes match the declared manifest values. The corrected manifest and I3.1 validation both record no historical artifact mutation.

## Proposed stratification dimensions (not applied)

1. Corrected representative versus non-representative.
2. C-primary cluster, crossed with unigram/bigram.
3. C-score decile within cluster, preserving all eight clusters.
4. Auxiliary evidence group: C-supported, C+A, C+B, and C+A+B; keep A-only and B-only separate.
5. Chunk support and parent-document support buckets, separately per contrast.
6. Score missingness and support status.
7. Preserved source-category prefix where present, without treating it as source-family.

## Suggested sample-size ranges (not selected)

- Corrected representatives: review all 48 because the population is small and deterministically bounded.
- C-primary non-representatives: approximately 80–160 total, with a minimum per cluster and a proportional remainder.
- A-only: approximately 30–60; B-only: approximately 60–120, retaining unit-type/support strata.
- Ambiguous/conflicting and negative: approximately 30–60 each, kept separate.
- Low-support: approximately 30–100 as a selection-blindness check only, stratified by unit type and missing/support bucket.

These are planning ranges, not selected samples or prevalence estimates. Final sizes require a declared review burden, desired precision, and any double-review requirement; chosen samples must be deterministic and carry inclusion probabilities.

## Unresolved methodological decisions

1. Whether to review all 48 representatives plus a larger or smaller fraction of the 1,585 C-primary remainder.
2. Exact within-cluster allocation and equal-count versus fixed-tail C-score bins.
3. Whether A-only/B-only allocation should be proportional by unit type or deliberately equalized to characterize auxiliary contributions.
4. How to obtain and independently verify source-family labels and context text hashes for non-clustered populations.
5. Whether low-support review is only a selection-blindness check; it must not be treated as relevance evidence.
6. Whether the eventual human protocol requires double-labeling, adjudication, or a predeclared `DEFER` treatment.

## Stop condition

The audit stops here. No samples, review sheets, inclusion decisions, lexicon entries, weights, freeze, or evaluation access were performed.
