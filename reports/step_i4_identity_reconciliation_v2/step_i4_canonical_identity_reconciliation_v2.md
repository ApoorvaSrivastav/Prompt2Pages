# I4 canonical lexical identity reconciliation v2

**Status: PASS_WITH_DOCUMENTED_LIMITATION.** This is a deterministic, non-destructive identity mapping for I4 review. It does not select samples, generate review sheets, make inclusion decisions, assign final lexicon entry IDs or weights, freeze the lexicon, or access evaluation data.

## Identity definition

Canonical review identity is the exact tuple `(normalization_version, normalized_term, term_type)` using normalization version `sha256-normalized-term-unit-v1`. `term_type` is retained as a distinct dimension. Each identity receives a deterministic `cri1_` SHA-256 identifier from sorted-key canonical JSON. These are review identities, not final `lex1_` lexicon entry IDs.

## Reconciliation counts

| Measure | Count |
|---|---:|
| Candidate records | 2,195,038 |
| Unique candidate IDs | 2,195,038 |
| Canonical lexical identities | 2,195,038 |
| Duplicate lexical identities | 0 |
| Records involved in duplicate identities | 0 |
| Extra records beyond one per identity | 0 |
| Cross-classification collision identities | 0 |
| Records in cross-classification collisions | 0 |
| Exact duplicate evidence identities | 0 |

## Prior duplicate-count discrepancy

The prior [duplicate identity report](../step_i4_remediation_v1/duplicate_identity_reconciliation_report_v1.md)
reported 206 duplicate identities involving 449 records. That report also
states that its counts came from a materialized CSV because Parquet inspection
was unavailable. Re-reading the authoritative revised-I3 Parquet with exact
string values finds **0 duplicate identities** and **0 cross-classification
collisions** across all 2,195,038 records. All 449 prior mapping IDs were found,
but they correspond to 449 distinct exact `(normalized_term, term_type)` keys.

The prior rows include distinct numeric-looking strings such as `0`, `00`,
`000`, and `0000`; this is consistent with a CSV type-coercion/materialization
problem, but the prior report is preserved unchanged and this reconciliation
does not rewrite it. The row-level comparison is in
[`prior_duplicate_mapping_reconciliation_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/prior_duplicate_mapping_reconciliation_v2.csv).

## Evidence preservation

[`candidate_to_identity_mapping_v2.parquet`](../../data/analysis/step_i4_identity_reconciliation_v2/candidate_to_identity_mapping_v2.parquet) contains every original candidate row and all original candidate columns, with only deterministic identity and representative-membership columns added. Separate A/B/C scores, support counts, classifications, source/provenance fields, and context-reference fields are not averaged, combined, or discarded.

[`canonical_identity_mapping_v2.parquet`](../../data/analysis/step_i4_identity_reconciliation_v2/canonical_identity_mapping_v2.parquet) contains exactly one row per canonical identity and references all associated candidate IDs. The candidate mapping is the evidence source for all identity members; no canonical row substitutes for the original evidence records.

The [`cross_classification_collisions_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/cross_classification_collisions_v2.csv) report identifies every cross-group identity and lists its candidate IDs and classification groups. Corrected representative membership is retained in the candidate mapping and identity references.

## Population views

[`population_candidate_vs_identity_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/population_candidate_vs_identity_v2.csv) reports candidate-record counts and identity-level counts for every revised classification group. Identity counts are not additive across groups when a canonical identity is shared.

## Validation

- Every candidate ID maps to exactly one `cri1_` identity; candidate IDs are unique.
- Every original candidate record is preserved in the candidate-to-identity Parquet.
- The candidate Parquet's documented `(unit_type, normalized_term)` ordering was checked with zero violations.
- The authoritative Parquet contains 0 duplicate identities and 0 cross-classification collisions; the prior CSV-derived 206/449 report is explicitly reconciled rather than silently accepted.
- Context references remain in the preserved source/context columns; context-integrity closure remains PASS.
- Corrected representatives: 48 retained as membership metadata.
- No evaluation data was accessed and no frozen I1/I2/I3/I3.1 artifact was modified.

Detailed machine-readable assertions are in [`identity_reconciliation_validation_v2.json`](../../data/analysis/step_i4_identity_reconciliation_v2/identity_reconciliation_validation_v2.json); input and output hashes are in [`identity_reconciliation_manifest_v2.json`](../../data/analysis/step_i4_identity_reconciliation_v2/identity_reconciliation_manifest_v2.json).

## Unresolved methodological decisions

This mapping does not decide whether a human decision is recorded once per canonical identity or how conflicting classification evidence should be displayed in a review workflow. It only establishes the identity key and preserves all candidate-level evidence. Sampling population, allocation, review methodology, inclusion/exclusion decisions, final lexicon IDs, weights, and lexicon freeze remain pending explicit approval.
