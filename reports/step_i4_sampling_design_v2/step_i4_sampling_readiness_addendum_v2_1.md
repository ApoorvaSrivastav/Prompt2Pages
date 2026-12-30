# Step I4 minimal sampling readiness addendum v2.1

**Disposition: `READY_FOR_HUMAN_APPROVAL`**

This is a minimal addendum to the existing v2 design. The v2 artifacts remain
unchanged. No sample was drawn, no review sheet or context bundle was created,
and no evaluation data was accessed.

## Check 1 — C-primary allocation

**PASS after wording correction.** The actual allocation table contains **40**
C-primary strata:

`8 cluster IDs × 5 within-cluster C-score rank quintiles = 40 strata`

Each stratum proposes 4 identities, for **160 C-primary non-representatives**.
The v2 proposal text saying “20 equal-coverage allocations” was incorrect and
must be read as “40 cluster/quintile allocations.” No allocation was changed.

## Check 2 — unigram/bigram feasibility

**PASS.** All 51 proposed allocation rows satisfy
`proposed_sample_size <= actual_stratum_population`:

- A-only: 24 unigram / 24 bigram; feasible.
- B-only: 48 unigram / 48 bigram; feasible.
- Ambiguous/conflicting: 24 unigram / 24 bigram; feasible.
- Negative/non-discriminative: 24 unigram / 24 bigram; feasible.
- Low-support: 30 unigram / 30 bigram; feasible.
- C-primary: 4 in each of 40 actual cluster/quintile strata; feasible.
- Representatives: census of 48; feasible.

No stratum had a feasibility violation.

## Check 3 — reproducibility specification

**PASS with this minimal specification addendum.** The existing seed is
`20261230`. A later approved draw must use:

1. `numpy.random.Generator(numpy.random.PCG64(20261230))`, initialized once
   for the complete draw.
2. Strata processed in lexicographic order by the exact `stratum` value in
   [`proposed_allocation_by_stratum_v2.csv`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_population_tables/proposed_allocation_by_stratum_v2.csv).
3. Candidate identities within each stratum sorted ascending by
   `canonical_review_id` before drawing.
4. Sampling without replacement using the proposed stratum size.
5. Output rows sorted by `(stratum, canonical_review_id)` and retaining the
   stratum population, proposed sample size, seed, PRNG, and realized inclusion
   probability.

This specifies a deterministic later draw without executing one. The
repository currently has no sampling-draw runner; adding or running one is
outside this readiness check.

## Execution contract after approval

The approved draw must consume the existing
[`step_i4_sampling_design_config_v2.json`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json),
the allocation table linked above, and this addendum. The future runner must
implement the PRNG/order/method contract above and write a new versioned sample
manifest. A representative command contract is:

```text
PYTHONPATH=. ./.venv/bin/python scripts/run_step_i4_sampling_draw.py \
  --config data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json \
  --readiness-addendum reports/step_i4_sampling_design_v2/step_i4_sampling_readiness_addendum_v2_1.md
```

This command is **not currently executable** because the draw runner does not
exist and was intentionally not created in this task. It is the exact
post-approval execution contract, not an instruction to run now.

## Final readiness

The 508-identity allocation is retained unchanged. The only correction is the
description of 40, not 20, C-primary cluster/quintile strata, plus the minimum
PRNG and stable-ordering specification needed for a future reproducible draw.

`READY_FOR_HUMAN_APPROVAL`
