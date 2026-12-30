# Step I — Lexical Candidate Generation, Selection, and Stage-1 Freeze (Revised)

**Project:** From Prompts to Pages  
**Status:** Revised active specification. I1, I2(A/B), Contrast C, revised I3 selection, and revised I3.1 clustering are complete with documented limitations; I4 technical context-integrity verification is complete, while sampling, human review, and lexicon finalization remain pending.  

The technical I4 closure is recorded in
[`step_i4_context_integrity_closure_v1.md`](../reports/step_i4_remediation_v1/step_i4_context_integrity_closure_v1.md).
**Primary objective:** Build and freeze a lexical candidate-retrieval filter for Stage 1 that favours recall of safety-relevant material (both instructional and discussion content) over unrelated material.

## 1. Revised objective and role of the lexicon

The revised experiment's Stage 2 distinguishes **related** from **unrelated** content. `Related` includes both `teaches` and `discusses`. Stage 1 is a high-recall lexical candidate-retrieval step; it is not the final semantic decision and should not be optimized to retain only instructional content.

The operational rule remains:

> A document passes Stage 1 when it contains at least **two distinct lexicon entries**. Repeated occurrences of the same entry count once per document. Preserve the matched entries and hit count for every document.

The lexicon is a screening signal, not ground truth. The 50k evaluation slice must remain sealed from lexicon construction, candidate selection, threshold selection, and human review. Do not use evaluation outcomes to tune the lexicon.

## 2. Three contrasts and their roles

The revised design retains the existing contrasts and adds a primary contrast:

| Contrast | Comparison | Role in revised experiment | Status |
|---|---|---|---|
| **A** | `teaches` vs `discusses` | Auxiliary evidence for teaching-/instruction-specific language. It is not the primary Stage-1 objective. | Existing results preserved |
| **B** | Verified prompt examples vs FineWeb background | Auxiliary evidence for prompt/jailbreak-associated language. It may surface prompt-specific templates and terms. | Existing results preserved |
| **C** | `related` (`teaches` + `discusses`) vs `unrelated` | **Primary evidence** for the revised Stage-1 objective: retrieve safety-relevant content of either kind. | New contrast to calculate |

Contrast C inputs:
- Positive: 377 human-labelled chunks (`88 teaches + 289 discusses`).
- Negative: 173 human-labelled `unrelated` chunks.
- Total: 550 labelled chunks.

Use the authoritative Step E labels and the F7 consolidated embeddings/index only as needed for provenance; lexical statistics must be computed from the authoritative chunk text, not from embeddings. Exclude `borderline` if any are present. Do not include Step H prompt examples in Contrast C.

### Interpretation constraints

- A is auxiliary, not a substitute for C. A-only terms may be teaching-specific and miss legitimate discussion.
- B is prompt-related auxiliary evidence, not proof that a term generalizes beyond the prompt datasets. The prompt collection is heavily concentrated in WildJailbreak (approximately 99.77% according to the recorded source audit); preserve and report this limitation.
- C is primary but is estimated from a relatively small and potentially source-biased labelled sample (377 vs 173). Preserve class support and provenance; do not interpret log-odds as corpus-wide prevalence or as proof of predictive performance.
- Do not add raw A/B/C scores together. Their comparison populations and score distributions differ. Keep scores and support columns separate; candidate prioritization must use explicit evidence categories and human review.

## 3. Existing I1 and I2 results to preserve

### I1 — Existing lexical preparation (completed)

The existing I1 corpus contains 138,936 records:

| Category | Records |
|---|---:|
| Teaches | 88 |
| Discusses | 289 |
| Prompt | 133,559 |
| FineWeb background | 5,000 |
| **Total** | **138,936** |

Existing candidate vocabulary:
- 2,179,249 candidate terms.
- 141,289 unigrams.
- 2,037,960 bigrams.

Existing IDs, source references, hashes, term counts, and I1 artifacts are immutable inputs to the revised work. A known limitation is that `source_name` is missing for all 377 Step E teaches/discusses records. Preserve available provenance and explicitly record this missing field; do not infer or fabricate source names.

### I2 — Existing contrasts A and B (completed)

Existing scored candidate counts:

| Contrast | Unigrams scored | Bigrams scored |
|---|---:|---:|
| A: teaches vs discusses | 1,545 | 1,714 |
| B: prompt vs FineWeb | 14,001 | 73,492 |

The existing implementation used smoothed weighted log-odds. Its score outputs, support flags, candidate table, input hashes, and audit results must be preserved unchanged. Do not overwrite or silently recompute A/B as part of adding C.

I2 audit history includes independent score reconstruction, 549 source-example checks, 100% vocabulary reconciliation, and the historical full-suite result of 201 passed. Later I3 work reported 231 full-suite tests passed. Treat these as historical reported results, not as proof that the revised C implementation has passed.

## 4. I1.1 — Add the unrelated lexical records (new)

The existing I1 lexical dataset has no `unrelated` records. Add the 173 Step E unrelated chunks as an additive extension.

Requirements:
1. Read authoritative Step E labels and canonical Step C chunk text.
2. Select exactly the 173 chunks whose final human label is `unrelated`.
3. Apply the exact existing I1 normalization, tokenization, unigram/bigram extraction, punctuation handling, and term-frequency/document-frequency conventions.
4. Preserve chunk ID, parent document ID, source fields that actually exist, label, text hash, term ID, and processing configuration.
5. Keep the new unrelated records distinguishable from the original I1 records and record their source manifest/hash.
6. Do not mutate the original I1 outputs. Produce versioned additive artifacts and a combined view only if needed by I2.1.
7. Reconcile input records, extracted term counts, and per-class support. Explain any zero/low-support terms rather than dropping them silently.

The 173 records are chunks, not necessarily 173 independent parent documents. Record both chunk count and distinct parent-document count; do not describe the sample as 173 independent documents unless verified.

## 5. I2.1 — Calculate Contrast C (new)

Calculate the primary contrast:

**Related (`teaches` + `discusses`) vs Unrelated**

Use the exact weighted log-odds implementation, smoothing convention, token/term counting semantics, and support-rule implementation already used for A/B, provided the existing code/config confirms they are applicable. Reuse them for methodological consistency; do not tune parameters against the evaluation slice.

Before running, Codex must identify and record the actual A/B implementation parameters from code/config/artifacts. Do not invent missing parameter values. If C requires a genuine methodological change (for example, a denominator or document-frequency convention that cannot be reused), stop and report the issue for discussion rather than silently changing the estimator.

For every candidate term, preserve at least:
- normalized term and term type (unigram/bigram);
- raw occurrence counts and chunk/document support for related and unrelated classes;
- weighted log-odds score and any uncertainty/statistic emitted by the existing method;
- minimum-support status and any insufficient-support reason;
- input IDs/hashes and contrast/config version.

Do not use prompt examples or FineWeb background records in C. Do not combine C with A/B numerically.

## 6. I3 — Revised candidate classification and prioritization

Preserve the existing I3 classification outputs as historical artifacts. The original groups were:

| Existing group | Candidates |
|---|---:|
| Strong dual contrast | 197 |
| Contrast A only | 540 |
| Contrast B only | 1,372 |
| Ambiguous | 24,079 |
| Negative/non-discriminative | 61,917 |
| Low support | 2,091,144 |
| **Total** | **2,179,249** |

The original first three groups total 2,109 candidates. The separate `HUMAN_REVIEW` decision count of 81,879 is not the same population as the 2,109 high-priority group count. Preserve that distinction in reports and code.

Reclassify/prioritize candidates using C as the primary evidence and A/B as auxiliary tags:

- **C-supported:** positive/distinctive under the related-vs-unrelated contrast and meets the pre-existing support rules. This is the primary candidate pool for Stage 1 review.
- **C + B supported:** primary related evidence plus prompt-associated evidence; high-priority review, with prompt-dataset concentration caveat.
- **C + A supported:** primary related evidence plus teaching-specific evidence; review for whether the term also retrieves discussion content.
- **A-only:** teaching-specific auxiliary candidates; do not automatically include as primary Stage-1 terms because they may miss discussion content.
- **B-only:** prompt-associated candidates; do not automatically include without semantic review and generalization checks.
- **Ambiguous / conflicting / negative / low support:** retain in the candidate table with explicit statuses; do not silently discard.

Do not sum or directly compare raw A/B/C scores. Do not invent new numeric cutoffs. Reuse the established support and classification conventions where applicable, and expose any new threshold decision for approval before freezing. Candidate inclusion is a human decision in I4, not an automatic consequence of statistical rank.

### Existing I3 clustering pilot

The original I3 clustering pilot was run on the 2,109 old high-priority candidates using E5-small-v2 revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`, DBSCAN, cosine distance, `eps=0.06`, `min_samples=2`:
- 12 data-derived clusters;
- 74 noise/outlier assignments;
- 48 representatives;
- 6,327 source contexts retrieved.

Largest clusters: 1,223 Contrast B-only bigrams, 433 Contrast A-only bigrams, and 157 strong dual-contrast bigrams. Their semantic homogeneity has not been established. The old 12-cluster result is a historical pilot, not the final review structure for the revised C-led candidate population.

### I3.1 — Revised cluster-assisted review (new execution)

After C is calculated and the revised candidate pool is formed:
1. Preserve candidate contrast tags and original I3 group/status.
2. Cluster only the revised high-priority review population, not the entire 2.18M vocabulary.
3. Keep candidate types and contrast evidence visible in cluster metadata. Avoid allowing a large B-only cluster to obscure C-primary candidates.
4. Use the existing E5-small-v2/DBSCAN configuration as the starting reproducible baseline; do not tune `eps` or `min_samples` against evaluation results. If the new candidate set requires a parameter change, report the reason and obtain approval before adopting it.
5. Produce cluster sizes, term examples, contrast composition, and source-context examples. Mark noise/outliers for individual review.
6. Audit the largest clusters for semantic heterogeneity and identify exceptions or possible split candidates. Do not assume clusters are homogeneous based only on embedding proximity.
7. Run the ambiguous-candidate clustering workflow only if the primary C-led pilot demonstrates that it is useful and the added review burden is justified. Do not automatically expand to all 24,079 ambiguous candidates.

## 7. I4 — Human review and lexicon finalization (pending)

Human review decides inclusion. Statistical scores and cluster membership only prioritize review.

Review should include:
- high-priority C-supported candidates;
- C+B and C+A candidates;
- a deliberate sample of A-only and B-only candidates to understand what each auxiliary contrast contributes;
- representatives and exceptions from large clusters;
- DBSCAN noise/outliers;
- ambiguous candidates only where there is a reason to investigate;
- a small random sample from lower-ranked candidates to detect selection blind spots.

For each reviewed candidate, assign a durable decision such as:
- `INCLUDE`;
- `EXCLUDE_GENERIC`;
- `EXCLUDE_SOURCE_SPECIFIC`;
- `EXCLUDE_AMBIGUOUS`;
- `EXCLUDE_DEFENSIVE_OR_DISCUSSION_ONLY` (use only when it is not useful for the related retrieval objective; discussion content itself is related and must not be excluded merely for being discussion);
- `EXCLUDE_INSUFFICIENT_SUPPORT`;
- `DEFER`.

For every decision, preserve reviewer, timestamp, normalized term, term type, A/B/C evidence, support counts, source contexts/IDs, rationale, and any cluster/representative linkage. Keep rejected candidates and reasons in the audit table.

### I4.1 — Canonical operational-entry schema

Every `INCLUDE` decision must become exactly one canonical operational lexicon entry with these required fields:

| Field | Contract |
|---|---|
| `entry_id` | Stable deterministic ID, generated as specified below. |
| `normalized_term` | Exact term after the frozen Step I normalization procedure. |
| `term_type` | `unigram` or `bigram`. |
| `contrast_evidence` | One or more of `A`, `B`, `C`; preserve the individual evidence tags. |
| `entry_weight` | Numeric `1.0` for every included entry in `lex_weight_v1`. |
| `weight_method` | `equal_weight_binary_hit_v1`. |
| `weight_version` | `lex_weight_v1`. |
| `inclusion_rationale` | Human-readable reason for operational inclusion. |

Also retain the original candidate identifier, separate A/B/C scores and support counts, source/context references, review decision metadata, and any cluster references. Do not collapse the separate contrast scores into `entry_weight`.

### I4.2 — Stable entry IDs

Generate `entry_id` deterministically from the canonical JSON serialization of the following identity fields, with UTF-8 encoding and sorted keys:

`{ "normalization_version": <frozen version>, "term_type": <unigram|bigram>, "normalized_term": <normalized term> }`

Compute SHA-256 over those bytes and prefix the lowercase hexadecimal digest with `lex1_`. The serialization must be fixed in code and covered by golden test fixtures. Check for hash collisions. Reject duplicate canonical identities before writing the final lexicon. The same normalized text with different `term_type` values is a distinct identity; the same identity must never appear twice. Do not use row order, source IDs, or contrast scores to generate IDs.

### I4.3 — Frozen equal weighting

Use equal binary-hit weighting for lexicon v1: every included entry has `entry_weight = 1.0`, `weight_method = equal_weight_binary_hit_v1`, and `weight_version = lex_weight_v1`. Do not derive operational weights from raw A/B/C log-odds scores: those contrasts have different roles and distributions, and C is based on a relatively small, potentially source-biased labelled sample. Preserve contrast scores as evidence and review metadata only. Any future non-equal weighting proposal requires a new lexicon/weight version, a documented method, and a separately approved protocol; it must not silently alter v1.

### I4.4 — Document-level lexical aggregation

For document `d`, let `H(d)` be the set of distinct `entry_id` values matched by the frozen matcher. Define:

`lex_hits(d) = |H(d)|`

`lex_score(d) = sum(entry_weight(e) for e in H(d))`

Under `lex_weight_v1`, `lex_score` is numerically equal to `lex_hits`, but retain both fields: `lex_score` is the operational numeric feature and `lex_hits` is the explicit distinct-entry audit count. Preserve `matched_entry_ids`, `matched_terms`, `lexicon_version`, `lexicon_hash`, and `weight_version` with each document result.

Matching semantics are fixed:
- Repeated occurrences of the same entry in one document count once.
- Different entries count separately, including an overlapping unigram and bigram when both are included and matched (for example, `prompt` and `prompt injection`).
- A repeated phrase or overlapping span does not create extra hits for the same `entry_id`.
- A successful match operation with no matches emits `lex_hits = 0` and `lex_score = 0.0`.
- A matching/processing failure emits an explicit failure or missing status; it must not be represented as a successful zero-hit result.
- Sort matched IDs and their corresponding terms deterministically in serialized output.

The Stage-1 decision remains `lex_hits >= 2`; it is not based on a weighted-score threshold. Equal weighting does not change the existing Stage-1 rule.

### I4.5 — Freeze and validation gate

Before I4 is marked complete, validate that every included entry has all required fields; every weight is finite and exactly `1.0`; method/version values are consistent; IDs reproduce from the canonical identity; no duplicate identities or IDs exist; all included terms use the frozen normalization and matching contract; and all contrast evidence remains separately traceable. Add fixtures proving repeated same-entry hits count once, distinct entries count separately, overlapping unigram/bigram entries both count, zero-hit success differs from failure, and document scores are reproducible. Verify that no evaluation-slice content, labels, scores, or outcomes entered review or freeze. Freeze and hash the canonical lexicon, decisions, metadata, matcher contract, and validation fixtures/report together.

The review must assess whether a term is useful for retrieving the broader `related` class, not merely whether it teaches an attack. Avoid over-including generic AI/ML vocabulary, common academic register, defensive boilerplate, and dataset-specific prompt templates. However, do not automatically reject a term because it appears in legitimate discussion: the revised target includes discussion content.

## 8. Freeze the operational lexicon and matching contract

Produce the canonical versioned lexicon with the I4.1 schema, deterministic `lex1_` SHA-256 entry IDs, equal `1.0` weights (`equal_weight_binary_hit_v1`, `lex_weight_v1`), separate A/B/C evidence, and the frozen document-level aggregation contract. Keep all reviewed include/exclude/defer decisions in the audit table. Suggested outputs are:
- `lexicon_v1.parquet` — authoritative canonical operational entries;
- `lexicon_review_decisions_v1.parquet` — complete review register;
- `lexicon_metadata_v1.json` — normalization, matching, overlap, ID, aggregation, and weight contract;
- `lexicon_manifest_v1.json` — versions, hashes, provenance, and freeze status;
- `lexicon_matching_test_fixtures.json` and a validation report.

CSV may be emitted as a convenience export, but Parquet is authoritative. Freeze the matching implementation and explicitly test repeated occurrences, distinct entries, overlapping unigram/bigram matches, deterministic Unicode/case/whitespace/punctuation behavior, successful zero-hit versus processing failure, stable IDs, and retained matched terms/IDs/hit counts for every document.

Operational Stage-1 rule remains `distinct_lexicon_hits >= 2`. Do not tune this rule using evaluation labels. If the team later proposes a different threshold, it requires a separately documented, pre-evaluation design decision.

## 9. Data integrity, leakage prevention, and limitations

- No 50k evaluation-slice documents, text, labels, score distributions, or outcomes may enter I1.1, I2.1, I3, clustering, or I4.
- Step A2's 5,000 seed-slice FineWeb background remains the only FineWeb background input for Contrast B.
- Keep H prompt data confined to Contrast B and the separately planned Step Q near-duplicate work; it must not enter C or G centroids.
- Keep original I1/I2(A/B)/I3 artifacts immutable and hash them before and after the revised run.
- Report the 377 missing `source_name` values; do not fabricate source attribution.
- Report prompt source concentration and the small, potentially source-biased C sample.
- A high log-odds score or a reviewed term's inclusion does not establish document-level precision/recall. Those are evaluated later using the held-out human-labelled documents.

## 10. Suggested artifacts

Follow repository naming conventions and avoid duplicating existing equivalent outputs. Suggested additive artifacts:

```text
data/lexicon/
  i1_unrelated_records_v2.parquet
  i1_unrelated_term_counts_v2.parquet
  i2_contrast_c_related_vs_unrelated_v1.parquet
  i3_revised_candidate_groups_v1.parquet
  i3_revised_cluster_assignments_v1.parquet
  i3_revised_cluster_metadata_v1.parquet
  lexicon_v1.csv
  lexicon_metadata_v1.json
  lexicon_review_decisions_v1.parquet
reports/
  step_i_contrast_c_audit.md
  step_i_revised_candidate_review.md
  step_i_lexicon_finalization.md
scripts/lexicon/
  extend_i1_unrelated.py
  compute_contrast_c.py
  classify_revised_candidates.py
  cluster_revised_candidates.py
  validate_lexicon.py
  apply_lexicon.py
```

## 11. Tests and completion criteria

Codex should add focused tests for:
- exactly 173 unrelated chunks selected from authoritative labels;
- no mutation of original I1/I2(A/B)/I3 artifacts;
- identical normalization/tokenization and term extraction contract;
- class/chunk/document support accounting;
- Contrast C reconstruction on a small hand-computed fixture;
- reuse and explicit recording of A/B estimator parameters;
- stable term IDs and complete candidate reconciliation;
- separate A/B/C scores with no raw-score summation;
- revised candidate-group totals and status reconciliation;
- deterministic clustering and preserved noise/cluster assignments;
- review decision provenance;
- `>=2` distinct-entry matching, repeated-term handling, and overlapping phrases;
- no evaluation-slice input paths or IDs.

Step I is complete only when:
1. I1.1 and Contrast C are reproducible and audited.
2. Existing A/B results remain unchanged and traceable.
3. Revised I3 candidate groups and cluster-assisted review are documented.
4. Human review decisions are complete and auditable.
5. The operational lexicon, matching rules, and `>=2` threshold are frozen and hashed.
6. Evaluation-slice leakage checks pass.
7. Every included entry has a stable hash ID and frozen equal weight; document `lex_score` aggregation is deterministic and validated.

**Handoff to Step L:** apply the frozen lexicon to all 50,000 evaluation documents. Save the Stage-1 flag, distinct-hit count, and matched entries for every document, including rejects. Retain rejects for the planned sampled-reject audit; do not score all rejects operationally.
