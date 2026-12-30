# Step I2 Completion Audit

**Verdict: PASS WITH LIMITATIONS**

## Executive summary

The frozen I1/I2 artifacts were audited read-only. The two required artifact hashes remained unchanged. The reconstructed candidate vocabulary exactly matches the candidate table, support flags are consistent with the frozen configuration, and independently calculated weighted log-odds scores agree within floating-point tolerance. The main limitations are expected: punctuation-only/common-language enrichment is substantial, Step E lacks `source_name`, and the FineWeb 5k corpus is a sampled background reference.

## Artifact integrity

| Artifact | Expected SHA-256 | Before | After |
|---|---|---|---|
| `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/lexicon/i1_processed_records.parquet` | `bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283` | `bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283` | `bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283` |
| `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/lexicon/lexicon_candidates.parquet` | `0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c` | `0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c` | `0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c` |

No existing I1/I2 artifact, configuration, threshold, score, or source dataset was modified.

## Input and provenance

Processed rows: **138936**; categories: `{"discusses": 289, "fineweb": 5000, "prompt": 133559, "teaches": 88}`.

| Category | Field | Present | Total | Completeness |
|---|---|---:|---:|---:|
| discusses | record_id | 289 | 289 | 1.000 |
| discusses | source_category | 289 | 289 | 1.000 |
| discusses | source_document_id | 289 | 289 | 1.000 |
| discusses | chunk_id | 289 | 289 | 1.000 |
| discusses | original_text_hash | 289 | 289 | 1.000 |
| discusses | processing_version | 289 | 289 | 1.000 |
| discusses | source_reference | 289 | 289 | 1.000 |
| discusses | dataset_revision | 0 | 289 | 0.000 |
| discusses | source_name | 0 | 289 | 0.000 |
| teaches | record_id | 88 | 88 | 1.000 |
| teaches | source_category | 88 | 88 | 1.000 |
| teaches | source_document_id | 88 | 88 | 1.000 |
| teaches | chunk_id | 88 | 88 | 1.000 |
| teaches | original_text_hash | 88 | 88 | 1.000 |
| teaches | processing_version | 88 | 88 | 1.000 |
| teaches | source_reference | 88 | 88 | 1.000 |
| teaches | dataset_revision | 0 | 88 | 0.000 |
| teaches | source_name | 0 | 88 | 0.000 |
| prompt | record_id | 133559 | 133559 | 1.000 |
| prompt | source_category | 133559 | 133559 | 1.000 |
| prompt | source_document_id | 133559 | 133559 | 1.000 |
| prompt | chunk_id | 133559 | 133559 | 1.000 |
| prompt | original_text_hash | 133559 | 133559 | 1.000 |
| prompt | processing_version | 133559 | 133559 | 1.000 |
| prompt | source_reference | 133559 | 133559 | 1.000 |
| prompt | dataset_revision | 133559 | 133559 | 1.000 |
| prompt | source_name | 0 | 133559 | 0.000 |
| fineweb | record_id | 5000 | 5000 | 1.000 |
| fineweb | source_category | 5000 | 5000 | 1.000 |
| fineweb | source_document_id | 5000 | 5000 | 1.000 |
| fineweb | chunk_id | 0 | 5000 | 0.000 |
| fineweb | original_text_hash | 5000 | 5000 | 1.000 |
| fineweb | processing_version | 5000 | 5000 | 1.000 |
| fineweb | source_reference | 5000 | 5000 | 1.000 |
| fineweb | dataset_revision | 5000 | 5000 | 1.000 |
| fineweb | source_name | 0 | 5000 | 0.000 |

Step E `source_name` is unavailable for all Step E records. Parent document/page IDs, source family, record IDs, hashes, and annotation provenance remain available for tracing.

## Candidate reconciliation and support thresholds

Reconstructed vocabulary: **2179249**; candidate table vocabulary: **2179249**; missing: **0**; extra: **0**; support-flag mismatches: **0**.

The candidate table retains all union-vocabulary terms; terms do not disappear for low support. Low support is represented by false support flags and null contrast scores.

| Frozen support flag | Satisfies | Below threshold |
|---|---:|---:|
| contrast_a_teaches | 4664 | 2174585 |
| contrast_a_discusses | 14198 | 2165051 |
| contrast_b_prompt | 384462 | 1794787 |
| contrast_b_fineweb | 142390 | 2036859 |

## Punctuation and heuristic classification

Classification is a reproducible heuristic for audit diagnostics, not ground truth and does not alter the candidate table.

| Category | All candidates | Contrast A top 100 | Contrast B top 100 |
|---|---:|---:|---:|
| academic_research | 7699 (0.35%) | 0 | 2 |
| ambiguous_human_review | 1954396 (89.68%) | 145 | 194 |
| common_english | 128639 (5.90%) | 86 | 78 |
| domain_specific_safety | 7268 (0.33%) | 0 | 2 |
| generic_ai_ml | 15878 (0.73%) | 7 | 7 |
| generic_technical | 9364 (0.43%) | 2 | 2 |
| potentially_actionable_attack_related | 2029 (0.09%) | 3 | 0 |
| punctuation_containing_or_formatting | 50571 (2.32%) | 4 | 0 |
| punctuation_only | 3405 (0.16%) | 53 | 15 |

Punctuation-only terms are terms with no Unicode letters or digits: **3405 (0.16%)** of all candidates; top-100 counts are A=53 and B=15. Punctuation-containing terms with lexical content are retained separately by the heuristic. Unit-level counts are recorded in the audit CSVs and top-100 files.

## Independent scoring verification

Independent score comparisons: **90752**; maximum absolute difference: **0.000e+00**; tolerance: `1e-10`.

Positive Contrast A means enrichment in teaches over discusses. Positive Contrast B means enrichment in prompts over FineWeb. The independent implementation reconstructed raw occurrences, distinct-document sets, and the production prior formula from I1 records.

## Outputs

- `step_i2_top100_contrast_a.csv` and `step_i2_top100_contrast_b.csv`: all/unit-specific top-100 rankings.
- `step_i2_support_distribution.csv`: occurrence and document-frequency buckets by contrast, side, and unit.
- `step_i2_candidate_reconciliation.csv`: reconstructed-vocabulary comparison.
- `step_i2_scoring_verification.csv`: independent score comparisons.
- `step_i2_provenance_audit.csv`: provenance completeness by source category.
- `step_i2_source_example_verification.csv`: representative source-example trace checks.

## Findings by severity

- **Critical:** none found.
- **Major:** none found.
- **Minor:** Step E `source_name` is unavailable; it affects 377/377 Step E records but not ID-based tracing.
- **Observation:** common English, punctuation-only, formatting, and generic AI terms appear among high-ranked candidates. This is expected under the frozen lexical rules and must be handled by I3 human review; no terms were accepted or rejected here.
- **Observation:** FineWeb 5k is a sampled background reference, not a complete benign-web distribution.

## Stop condition

This audit stops before I3/I4. No lexicon freezing, candidate selection, threshold changes, filtering, or downstream evaluation was performed.
