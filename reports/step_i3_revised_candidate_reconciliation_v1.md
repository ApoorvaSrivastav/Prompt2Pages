# Step I3 — Revised Candidate Reconciliation

**Status: PASS_WITH_DOCUMENTED_LIMITATION**

- Candidate rows: **2195038**
- Unique candidate keys: **2195038**
- Duplicate candidate keys: **0**
- Input Contrast C SHA-256: `92231780e04dee6dfa4f0a811f71a5336db944fa3a69f6f48716790e1e466c71`
- Historical I1/I2 vocabulary: **2,179,249** unique keys
- New Contrast C vocabulary: **2,195,038** unique keys
- New keys versus historical vocabulary: **15,789**
- Historical keys missing from Contrast C: **0**

| Revised group | Count |
|---|---:|
| AMBIGUOUS_OR_CONFLICTING | 2330 |
| A_ONLY | 511 |
| B_ONLY | 22720 |
| C_A_B_SUPPORTED | 411 |
| C_A_SUPPORTED | 513 |
| C_B_SUPPORTED | 317 |
| C_SUPPORTED | 392 |
| LOW_SUPPORT | 2165770 |
| NEGATIVE_OR_NON_DISCRIMINATIVE | 2074 |

## Group by term type

| Revised group | Unigram | Bigram | Total |
|---|---:|---:|---:|
| C_SUPPORTED | 129 | 263 | 392 |
| C_B_SUPPORTED | 165 | 152 | 317 |
| C_A_SUPPORTED | 241 | 272 | 513 |
| C_A_B_SUPPORTED | 209 | 202 | 411 |
| A_ONLY | 141 | 370 | 511 |
| B_ONLY | 3,312 | 19,408 | 22,720 |
| AMBIGUOUS_OR_CONFLICTING | 1,148 | 1,182 | 2,330 |
| NEGATIVE_OR_NON_DISCRIMINATIVE | 800 | 1,274 | 2,074 |
| LOW_SUPPORT | 136,921 | 2,028,849 | 2,165,770 |

## Score/support reconciliation

| Measure | Count |
|---|---:|
| C sufficient-support rows | 5,792 |
| C insufficient-support rows | 2,189,246 |
| C null-score rows | 2,189,246 |
| A null-score rows | 2,191,779 |
| B null-score rows | 2,107,545 |
| Rows with null A/B support flags (C-only vocabulary) | 15,789 |

Every Contrast C row was emitted exactly once. Null scores were not converted to zero; sufficient-support non-positive scores are classified separately from insufficient-support rows. Historical I3 classifications are preserved by `term_id` where available. Historical I1/I2/I3 artifacts were not modified. The C5 text discrepancy remains documented in the upstream Contrast C manifest.
