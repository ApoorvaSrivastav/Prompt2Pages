# I4 duplicate normalized-identity remediation

**Status: BLOCKED FOR SAMPLING.** Duplicate identities are preserved and mapped, but they cannot be safely collapsed without changing established candidate semantics.

## Governing identity

The frozen implementation defines `TERM_ID_VERSION = sha256-normalized-term-unit-v1`. The audit identity is the tuple:

`(normalization_version=sha256-normalized-term-unit-v1, normalized_term, unit_type)`

The normalization contract is NFC, Unicode casefold, CRLF/CR normalization, Unicode-whitespace collapse to one ASCII space, outer trim, preserved punctuation, and the frozen tokenization/boilerplate rules in `src/prompt2pages/data/step_i.py`. The same normalized text with different `unit_type` values is distinct.

## Findings from the revised candidate table

| Measure | Count |
|---|---:|
| Candidate records | 2,195,038 |
| Duplicate lexical identities | 206 |
| Records participating in duplicate identities | 449 |
| Extra records beyond one row per identity | 243 |
| Cross-classification-group identities | 93 |
| Identities with different A/B/C score tuples | 97 |
| Identities with different support tuples | 196 |
| Identities with different provenance/reference tuples | 204 |
| Exact duplicate candidate records including candidate ID | 0 |
| Exact duplicate evidence identities, ignoring candidate ID | 2 |
| Exact duplicate evidence extra records, ignoring candidate ID | 2 |
| Duplicate candidate IDs | 0 |

“Exact duplicate evidence” means equal normalized term, term type, classification group, all recorded A/B/C scores, occurrence/support fields, and both source-reference fields, with only the candidate ID allowed to differ. The complete preserved evidence is in the mapping files; no original row was deleted or overwritten.

## By classification group

The machine-readable [duplicate_identity_by_group_v1.csv](../../data/analysis/step_i4_remediation_v1/duplicate_identity_by_group_v1.csv) reports duplicate-identity and candidate-record counts by revised classification group. A lexical identity can occur in more than one group; those collisions are not candidate-record duplicates because candidate IDs remain unique.

## Cause assessment

The collisions are primarily a candidate-construction/evidence-lineage issue, not a Unicode-normalization collision:

1. The frozen stable-ID formula was recomputed for the 449 duplicate-identity records. **206 records match the deterministic identity hash**, while **243 records do not**; this is consistent with one canonical stable-ID row plus additional emitted rows for the same lexical identity.
2. The 204 provenance-variant identities and 196 support-variant identities show that multiple evidence records were retained for the same lexical identity.
3. The 93 cross-group identities show that classification was applied to candidate rows without first enforcing a unique lexical identity across groups.
4. The two exact-evidence duplicate identities are pure duplicate emissions after the evidence tuple is held constant.

The audit does not silently infer whether the intended correction is deduplication, evidence aggregation, or classification precedence. Any such change would alter the established candidate semantics and requires an explicit methodological decision.

The underlying frozen candidate Parquet was located and its SHA-256 was verified against the I3 manifest; the exact value is recorded in the remediation manifest. Row-level Parquet inspection could not be completed because the repository-local Python/Parquet runtime is unavailable. The duplicate counts above were computed from the repository’s materialized revised-I3 CSV export, with that Parquet limitation explicitly recorded rather than inferred away.

## Canonical mapping

[canonical_identity_mapping_v1.csv](../../data/analysis/step_i4_remediation_v1/canonical_identity_mapping_v1.csv) is a deterministic, non-destructive mapping for every record participating in a duplicate lexical identity. It includes the frozen normalization version, normalized term, term type, original candidate ID, classification group, separate scores, separate support fields, and `mapping_status=DO_NOT_COLLAPSE`.

[duplicate_identity_summary_v1.csv](../../data/analysis/step_i4_remediation_v1/duplicate_identity_summary_v1.csv) contains one row per duplicate identity, with all candidate IDs and evidence-variation counts. [duplicate_values.csv](../../data/analysis/step_i4_population_audit_v1/duplicate_values.csv) remains the prior audit inventory; it was not modified.

## Decision / stop condition

No canonical representative, inclusion decision, lexicon ID, or weight is assigned. Sampling must not proceed until the project explicitly decides whether duplicate lexical identities are to remain separate evidence records or be reconciled under a new, versioned candidate-construction rule.
