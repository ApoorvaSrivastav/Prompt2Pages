# Step J5 input audit and verification

## Status

`PASS_WITH_LIMITATIONS`

## J5.1 input audit

The inspected J4 implementation is
`src/prompt2pages/data/step_j4_aggregation.py`; its contract is
`docs/step_j4_document_aggregation_contract.md`, schema is
`docs/step_j4_output_schema.md`, and freeze manifest is
`data/manifests/step_j4_manifest_v1.json`. J4's own audit reports
`PASS_WITH_LIMITATIONS` and says that no real J1/J2/J3 population outputs or
manifests were present. Therefore J5 has no real population-level J4 artifact
to process and makes no FineWeb population claim.

J5 uses J4's document-level `centroid_margin`, `rel_max`, `unrel_max`, and
`embedding_status`. Only finite, internally consistent margins with embedding
status `success` or `partial_success` enter quantile estimation. All other
rows remain in the output with explicit exclusion status and reason.

## J5.2 methodology

The implementation uses NumPy `method="linear"` at Q20/Q40/Q60/Q80. It applies
the inclusive-upper boundary convention specified in the contract and keeps
identical scores together. No jitter, imputation, random sampling, or
classifier score is used. Fewer than 25 eligible rows produces exploratory
bands and `PASS_WITH_LIMITATIONS`.

## J5.3 synthetic verification

`tests/test_step_j5_quantile_bands.py` uses synthetic J4-shaped rows only. It
covers linear quantiles and deterministic ordering, repeated values and empty
bands, missing/NaN/infinite/inconsistent values, failed embedding status,
small populations, and duplicate IDs. The fixture is
`tests/fixtures/step_j5_synthetic_case.json` and is not population data.

## Limitations and scope boundary

Population-level quantile values and band counts are unavailable until a
validated real J4 population artifact exists. A3 was not accessed; J6 was not
started; J4 and upstream frozen contracts/artifacts were not modified. No
classification threshold or combined detection score was introduced.
