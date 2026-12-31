# J5 output schema

`J5Output.document_features` contains every input J4 document exactly once,
sorted by `doc_id`, preserving all J4 fields. J5 adds:

| Field | Meaning |
| --- | --- |
| `centroid_quantile_band` | One of `B1_LOWEST`, `B2_LOW`, `B3_MIDDLE`, `B4_HIGH`, `B5_HIGHEST`, or null for excluded rows |
| `centroid_band_status` | `assigned`, `insufficient_population`, `missing_centroid_margin`, `invalid_centroid_margin`, `embedding_failed`, or `not_eligible` |
| `centroid_band_exclusion_reason` | Explicit reason for excluded rows; null for eligible rows |
| `centroid_quantile_method` | Always `linear` |
| `centroid_quantile_contract_version` | Always `j5-centroid-margin-quantile-bands-v1` |

`band_summary` has one row for every band, including empty bands, with lower
and upper boundaries, count, eligible percentage, minimum, maximum, mean, and
median margin. `provenance` records the input artifact identities, method,
quantile values, boundary convention, tie behavior, and minimum population.
`reconciliation` records input/output counts and all exclusion, tie, and empty
band counts.
