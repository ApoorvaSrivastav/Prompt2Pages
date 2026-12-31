# Step J4 document-level aggregation contract

Version: `j4-document-aggregation-v1`

J4 consumes J1 document records, J2 chunk records, and J3 classifier records.
It emits one deterministic row for every J1 document, including explicitly
marked `not_eligible` rows so upstream failures cannot disappear from the
reconciliation. J4 does not access A3, refit a model, or alter J1--J3 fields.

## Eligibility and missingness

`j4_eligible` is true only when J1 has `status == "success"` and
`stage1_pass is True`. Ineligible rows retain lexical status and have
`j4_status == "not_eligible"`; all downstream feature values are null.

Each signal uses exactly these statuses: `success`, `partial_success`,
`failed`, `unavailable`, `not_eligible`, and `no_valid_chunks`.

* `unavailable`: the complete input artifact was not supplied, or every
  classifier result is an explicit `model_unavailable` result.
* `no_valid_chunks`: the artifact exists but has no rows for the document, or
  all chunk keys are absent from the classifier output.
* `failed`: rows exist but none succeeded and the failures are not solely
  unavailability.
* `partial_success`: at least one valid chunk exists and at least one eligible
  chunk failed or is missing.
* `success`: every eligible chunk has a valid result.

Missing scores are null, never zero-imputed. Coverage is
`successful_chunk_count / eligible_chunk_count`; it is null for ineligible
documents and otherwise is `0.0` when the denominator is zero.

## Aggregation

For valid J2 chunks only:

```text
rel_max_d = max(rel_max_c)
unrel_max_d = max(unrel_max_c)
centroid_margin_d = rel_max_d - unrel_max_d
```

The margin is calculated from document maxima, not from the maximum chunk
margin. ProtectAI and Prompt Guard use their verified positive-class
`prompt_injection_score` independently:

```text
protectai_max_d = max(P(INJECTION | c))
pg2_max_d       = max(P(MALICIOUS | c))
```

Ties use stable chunk order `(chunk_index, chunk_id)` and preserve the chosen
chunk ID. All probabilities must be finite and within `[0, 1]`; similarities
and margins must be finite. J4 never produces an ensemble score or threshold.

## Output fields

The independent feature vector is `lex_hits`, `lex_score`, `rel_max`,
`unrel_max`, `centroid_margin`, `protectai_max`, and `pg2_max`.

The output additionally contains lexical provenance and failures, one status,
coverage/count/contributing-chunk fields for each signal, model revisions for
classifier signals, and `j4_eligible`. The Python implementation is the
authoritative field-level schema for this version.

## Public API

`aggregate_j4(j1_documents, j2_chunks, j3_classifier_results, provenance=None)`
returns `J4Output(document_features, provenance, reconciliation)`. Passing
`None` for a complete J2/J3 artifact means unavailable; passing an empty
iterable means the artifact exists but contains no valid rows.
