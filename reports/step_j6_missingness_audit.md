# Step J6 verification

## Failure matrix

| Scenario | Observed behavior |
|---|---|
| Lexical failure | J1 `failed`; null score/decision fields retained |
| Stage-1 rejection | J2/J3/J4/J5 retain explicit not-eligible status |
| Embedding failure | J2 chunk has null semantic fields and failure status; J4 does not treat it as unrelatedness |
| ProtectAI unavailable | J4 ProtectAI score remains null with explicit unavailable/partial status |
| Prompt Guard failure / partial coverage | J3 row is retained; J4 status is partial and score is not zero-imputed |
| No valid chunks / missing margin | J4/J5 use explicit no-valid-chunks or missing-margin status |
| Invalid numeric margin | J5 excludes the row with invalid status and retains it |
| Tied boundaries | J5 deterministic inclusive-upper assignment keeps equal margins together |

A successful low classifier probability remains distinguishable from unavailable/failed inference. No tested failure was converted to a low score or unrelatedness.
