# Step I4 sampling design validation

**Status: PASS_WITH_DOCUMENTED_LIMITATION — design-only validation.**

- Authoritative candidate records, candidate-to-identity mapping, and canonical identity mapping reconcile at 2,195,038 rows.
- Duplicate canonical identities and cross-classification collisions are zero in the authoritative Parquet.
- Corrected representatives: 48/48 linked.
- C-primary: 1,633 total; 48 representatives; 1,585 non-representatives.
- Proposed allocation arithmetic and inclusion-probability formulas are validated in `step_i4_sampling_design_validation_v2.json` and `proposed_allocation_by_stratum_v2.csv`.
- Repeated population-analysis runs must compare all table hashes before any later sampling execution.

Limitations: parent-document IDs and source-family labels are unavailable or only partially available in the current artifacts. No missing fields were inferred. No sample or review sheet was generated.
