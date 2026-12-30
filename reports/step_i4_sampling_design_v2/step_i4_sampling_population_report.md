# Step I4 sampling population analysis and design proposal v2

**Status: DESIGN ONLY — PROPOSED PARAMETERS ARE NOT APPROVED AND NO SAMPLE WAS DRAWN.**

## Verified population

The authoritative revised-I3 Parquet and completed canonical identity mapping
were independently read. Candidate records: **2,195,038**; unique
candidate IDs: **2,195,038**; canonical identities:
**2,195,038**; duplicate identities: **0**; cross-classification
collisions: **0**; corrected representatives linked: **48/48**. The seven
review populations reconcile to **2,195,038** records.

The prior v1 CSV duplicate finding is not used here; its 206/449 result is
reconciled in the canonical identity v2 report. Group counts are candidate
records and canonical identity counts separately, and are equal here because
the authoritative mapping has no duplicate identities.

## Population distributions

Machine-readable tables are in
[`step_i4_sampling_population_tables/`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_population_tables/):

- population and term-type counts;
- separate A/B/C score distributions, missingness, and non-finite counts;
- separate chunk and parent-document support distributions by contrast side;
- C-primary cluster, representative/non-representative, term-type, score, and support diagnostics;
- C-primary non-representative rank-quintile score bins;
- provenance completeness and context availability;
- proposed allocation arithmetic.

Source-family labels are unavailable in the authoritative revised-I3 Parquet;
the context verification records contain only partial source-family and
parent-document metadata, quantified in `context_availability_v2.csv`.
Preserved source-reference prefixes are not substituted for source families.
Context-integrity verification is PASS for all 9,798 references and 288
representative contexts. Source-document IDs are reported separately and are
not treated as parent-document IDs.

## Proposed design — not executed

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

## Context presentation and bias controls

The proposed review unit is one canonical identity with term type preserved.
The proposed context bundle shows the exact term, candidate ID, group,
separate scores/support, and up to three contexts from distinct parent
documents where available. Current artifacts provide parent-document IDs only
for a subset of context records, so no parent-document selection or context
bundle was generated. If approved after the missing-field coverage is resolved,
context selection should sort
deterministically by source category, source-document ID, chunk ID, and
context reference; it must never duplicate a context to reach three.

A two-pass presentation is proposed: first hide ranking and cluster-leadership
metadata to reduce anchoring, then reveal scores and diagnostic metadata for
adjudication. Human decisions remain authoritative: `INCLUDE`, `EXCLUDE`, or
`BORDERLINE`. Borderline decisions must remain explicit. Proposed exclusion
reasons are generic language, unrelated concept, false-positive risk,
source-specific artefact, redundant term, insufficient context, and other.

## Limitations and unresolved decisions

1. The exact sample sizes and allocation are proposed, not approved.
2. Parent-document identifiers are only partially available in current context records.
3. Source-family labels are unavailable in the revised-I3 population.
4. The design does not estimate prevalence unless the proposed random-within-stratum procedure is approved and realized with recorded inclusion probabilities.
5. Double-labeling, adjudication, and treatment of `BORDERLINE` remain methodological decisions.
6. No final lexicon IDs, weights, inclusion decisions, or freeze were created.

## Outputs and stop condition

See [`step_i4_sampling_design_proposal.md`](../../reports/step_i4_sampling_design_v2/step_i4_sampling_design_proposal.md),
[`step_i4_sampling_design_validation.md`](../../reports/step_i4_sampling_design_v2/step_i4_sampling_design_validation.md),
[`step_i4_sampling_design_config_v2.json`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json),
and [`step_i4_sampling_design_manifest_v2.json`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_manifest_v2.json).

No sample, annotation sheet, human label, lexicon change, downstream Step J
run, or evaluation access occurred. Stop here pending explicit human approval.
