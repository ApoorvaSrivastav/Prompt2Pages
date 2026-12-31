# Step J6 verification

## Result

`PASS`; 32 source documents, with 30 eligible lexical candidates plus explicit rejection and J1 failure cases.

## Representative observations

| Document | J1 | J4 embedding | ProtectAI | Prompt Guard | J5 band/status |
|---|---|---|---|---|---|
| `doc-00` | success | success | success | success | B4_HIGH |
| `doc-05` | success | failed | success | success | missing_centroid_margin |
| `doc-06` | success | success | success | unavailable | B4_HIGH |
| `doc-rejected` | success | not_eligible | not_eligible | not_eligible | missing_centroid_margin |
| `doc-j1-failure` | failed | not_eligible | not_eligible | not_eligible | missing_centroid_margin |

All J1, J2, J3, J4 and J5 outputs were produced through their public interfaces. No real FineWeb or A3 record was read.
