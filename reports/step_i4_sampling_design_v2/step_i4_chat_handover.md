# Step I4 chat handover

**Handover date:** 2026-12-30  
**Current status:** `READY_FOR_HUMAN_APPROVAL` for the proposed sampling design; sampling itself has **not** started.

## Read first

1. [AGENTS.md](../../AGENTS.md)
2. [Canonical Step I specification](../../docs/From_Prompts_to_Pages_Step_I_Lexicon_Construction.md)
3. [Sampling population report](./step_i4_sampling_population_report.md)
4. [Sampling design proposal](./step_i4_sampling_design_proposal.md)
5. [Readiness addendum v2.1](./step_i4_sampling_readiness_addendum_v2_1.md)
6. [Canonical identity reconciliation report](../step_i4_identity_reconciliation_v2/step_i4_canonical_identity_reconciliation_v2.md)
7. [Context-integrity closure](../step_i4_remediation_v1/step_i4_context_integrity_closure_v1.md)

## Verified state

- Authoritative revised-I3 candidate records: **2,195,038**.
- Candidate IDs: **2,195,038 unique**.
- Canonical identities: **2,195,038**.
- Authoritative Parquet duplicate identities: **0**.
- Cross-classification collisions: **0**.
- Corrected representatives: **48/48 linked**.
- Context integrity: **9,798/9,798 references verified**, including **288/288 representative contexts**.
- Historical I3 verifier: **PASS**.
- Focused tests: **54 passed** in the latest design/readiness validation.
- Full suite: **304 passed**.

The prior CSV-based duplicate audit reported 206 identities involving 449
records. It was independently reconciled against the authoritative Parquet;
all 449 IDs exist but have distinct exact `(normalized_term, term_type)` keys.
The prior report is preserved and must not be treated as authoritative for the
current identity count.

## Design state

The v2 design proposes **508 review identities**:

- 48 corrected representatives, census;
- 160 C-primary non-representatives across **40** strata: 8 clusters × 5 C-score rank quintiles, 4 per stratum;
- 48 A-only;
- 96 B-only;
- 48 ambiguous/conflicting;
- 48 negative/non-discriminative;
- 60 low-support, exploratory only.

A smaller **300-identity alternative** is recorded in the v2 configuration.
All sizes, strata, seed, and probabilities remain proposed and unapproved.

The v2.1 addendum specifies the later draw contract:

- seed `20261230`;
- `numpy.random.Generator(numpy.random.PCG64(20261230))`;
- strata processed by exact lexicographic `stratum` order;
- candidates sorted by ascending `canonical_review_id` within each stratum;
- without-replacement draw;
- output sorted by `(stratum, canonical_review_id)`.

No sampling runner exists and none was created in this task. The addendum
contains the post-approval command contract, but it must not be run until a
human approves the design and a reviewed draw implementation exists.

## Authoritative files

- [Design config](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json)
- [Design manifest](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_manifest_v2.json)
- [Readiness addendum JSON](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_readiness_addendum_v2_1.json)
- [Population tables](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_population_tables/)
- [Canonical candidate-to-identity mapping](../../data/analysis/step_i4_identity_reconciliation_v2/candidate_to_identity_mapping_v2.parquet)
- [Canonical identity mapping](../../data/analysis/step_i4_identity_reconciliation_v2/canonical_identity_mapping_v2.parquet)

## Next permitted action

Wait for explicit human approval of the proposed design. After approval,
implement or review the draw runner against the v2.1 PRNG/order contract,
record the realized sample and inclusion probabilities in a new versioned
manifest, and stop before human annotation unless separately authorized.

## Prohibited actions at handover

Do not draw samples, generate review sheets or context bundles, assign labels,
assign final lexicon IDs or weights, freeze the lexicon, run Step J, access
evaluation data, or modify frozen I1/I2/I3/I3.1 artifacts.
