# Step J5 centroid-margin quantile bands contract

Version: `j5-centroid-margin-quantile-bands-v1`

J5 consumes `J4Output.document_features` and assigns document-level sampling
bands from `centroid_margin` only. It is a relative semantic-similarity
stratification step, not a maliciousness, benignness, or taxonomy classifier.

## Input and eligibility

The authoritative input fields are `doc_id`, `centroid_margin`, `rel_max`,
`unrel_max`, and `embedding_status` from the J4 document-level schema. A row is
eligible only when `centroid_margin`, `rel_max`, and `unrel_max` are finite,
`centroid_margin == rel_max - unrel_max` within `1e-12` relative/absolute
tolerance, and `embedding_status` is `success` or `partial_success`.
Lexical, ProtectAI, and Prompt Guard statuses do not affect eligibility.

All input rows are retained. Missing margins, invalid values, failed or
unavailable embedding aggregation, and other ineligible rows receive explicit
`centroid_band_status` and `centroid_band_exclusion_reason` values.

## Quantiles and assignment

Q20, Q40, Q60, and Q80 are calculated with NumPy `method="linear"` over the
eligible margins. The assignments are:

* `B1_LOWEST`: margin `<= Q20`
* `B2_LOW`: `Q20 <` margin `<= Q40`
* `B3_MIDDLE`: `Q40 <` margin `<= Q60`
* `B4_HIGH`: `Q60 <` margin `<= Q80`
* `B5_HIGHEST`: margin `> Q80`

Equal scores are never split, jittered, or randomly perturbed. Equal quantile
boundaries can therefore produce empty or unequal bands; the condition is
recorded in provenance and reconciliation. Output rows are sorted by `doc_id`.

At least 25 eligible documents are required for a full five-band calculation.
Smaller populations receive exploratory assignments but are marked
`insufficient_population`, with run status `PASS_WITH_LIMITATIONS`.

## Output

Each row adds `centroid_quantile_band`, `centroid_band_status`,
`centroid_band_exclusion_reason`, `centroid_quantile_method`, and
`centroid_quantile_contract_version`. The output also includes four explicit
quantile values, a per-band summary, input provenance, and reconciliation
counts. J5 never produces a classifier score or threshold.
