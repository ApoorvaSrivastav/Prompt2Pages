# I4 population reconciliation remediation

**Status: PASS for candidate-record reconciliation; BLOCKED for sampling by unresolved duplicate-identity and context-hash decisions.**

| Population | Expected | Observed | Mutually exclusive candidate-record population |
|---|---:|---:|---|
| Corrected representatives | 48 | 48 | Yes |
| C-primary non-representatives | 1,585 | 1,585 | Yes |
| A-only | 511 | 511 | Yes |
| B-only | 22,720 | 22,720 | Yes |
| Ambiguous/conflicting | 2,330 | 2,330 | Yes |
| Negative | 2,074 | 2,074 | Yes |
| Low-support | 2,165,770 | 2,165,770 | Yes |

The seven populations sum to 2,195,038 candidate records. Candidate IDs are unique across the revised candidate table. They are mutually exclusive as candidate records because each row has one revised classification and the representative/non-representative split is by candidate ID.

They are **not** mutually exclusive as lexical identities: 206 `(normalized_term, unit_type)` identities span 449 records, including 93 identities crossing classification groups. See [duplicate_identity_summary_v1.csv](../../data/analysis/step_i4_remediation_v1/duplicate_identity_summary_v1.csv) and [canonical_identity_mapping_v1.csv](../../data/analysis/step_i4_remediation_v1/canonical_identity_mapping_v1.csv).

No records were deleted, merged, or reclassified. No samples were selected.
