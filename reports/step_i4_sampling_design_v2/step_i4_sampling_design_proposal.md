# Step I4 sampling design proposal

**DESIGN ONLY — PROPOSED, NOT APPROVED.**

## Scope

No sample was drawn and no review sheet was generated.

## Proposed allocation


Recommended design total: **508 proposed review identities**:

| Population | Proposed n | Method |
|---|---:|---|
| Corrected representatives | 48 | Census; inclusion probability 1.0 |
| C-primary non-representatives | 160 | 20 equal-coverage allocations across 8 cluster/score-quintile combinations |
| A-only | 48 | 24 unigram + 24 bigram |
| B-only | 96 | 48 unigram + 48 bigram |
| Ambiguous/conflicting | 48 | 24 unigram + 24 bigram |
| Negative/non-discriminative | 48 | 24 unigram + 24 bigram |
| Low-support | 60 | 30 unigram + 30 bigram; exploratory only |

The primary C design uses cluster identity (which already preserves C group and
term type) plus within-cluster C-score rank quintile. It avoids a full
Cartesian product while covering all eight clusters and the score range.
Auxiliary groups remain separate and are not allowed to dominate the budget.
Low-support remains separate and is not treated as evidence of relevance.

A smaller **300-identity alternative** is also proposed: 48 representatives,
96 C-primary non-representatives (12 per cluster), 24 A-only, 48 B-only, 24
ambiguous/conflicting, 24 negative, and 36 low-support. It provides less score
range coverage and is preferable only if the 508-identity workload is not
feasible.

For every proposed stratum, inclusion probability is `pi_h = n_h / N_h`; a
design-based weight, if later approved and actually sampled, would be
`1/pi_h`. Census strata have `pi_h = 1`. These are proposed probabilities,
not realized sample probabilities, because no sample was drawn.


## Inclusion probabilities

For each proposed stratum, `pi_h = n_h / N_h`; any later realized sample must record the actual stratum size and use `1/pi_h` only for an approved probability sample.
