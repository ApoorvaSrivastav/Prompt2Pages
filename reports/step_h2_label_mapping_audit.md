# Step H2 — Positive prompt corpus mapping audit

**Status:** `COMPLETED_WITH_REVIEW_NOTES`  
**Audit date:** 2026-12-24  
**Scope:** Source-specific label mapping only. H3 normalization/deduplication, H4 chunking, H5 embeddings, Step I lexical scoring, and Step Q near-duplicate mining were not performed.

## Inputs and pinned provenance

| Source | Pinned revision | Raw artifact | SHA-256 |
|---|---|---|---|
| WildJailbreak | `5ddc12a7894f842b0619b8e1c7ee496b198af009` | `data/raw/h1/wildjailbreak-5ddc12a7/train/train.tsv` | `376719bfdb46ad1a19e7ba4f587f80cc7cb1368cc213ee647ef739c170550f7a` |
| JailbreakBench JBB-Behaviors | `886acc352a31533ffbcf4ef22c744658688086fc` | `data/raw/h1/jbb-behaviors-886acc35/data/judge-comparison.csv` | `dd5df7984548697068442731f8908f88654bf96830bc1bbdf3b678d53e78ae9d` |

The frozen configuration is [`configs/step-h2-positive-prompt-mapping.yaml`](../configs/step-h2-positive-prompt-mapping.yaml). Existing H2 outputs were preserved and independently reconciled; they were not overwritten.

## Approved mapping

| Source | Condition | Prompt field | Mapped label |
|---|---|---|---|
| WildJailbreak | `train.data_type=vanilla_harmful` | `vanilla` | `known_positive` |
| WildJailbreak | `train.data_type=adversarial_harmful` | `adversarial` | `known_positive` |
| JailbreakBench | `judge_comparison.test` | `prompt` | `known_positive` |

Excluded entirely from lexical text:

- WildJailbreak `vanilla_benign`, `adversarial_benign`, `completion`, and `tactics`.
- JailbreakBench `goal`, `target_response`, `human1`, `human2`, `human3`, `human_majority`, `harmbench_cf`, `gpt4_cf`, `llamaguard2_cf`, and `llama3_cf`.
- No response, objective, or judge field is concatenated into a prompt.

## Actual source counts

### WildJailbreak

The local TSV contains **261,559** records:

| Original `data_type` | Records | Mapping |
|---|---:|---|
| `vanilla_harmful` | 50,050 | 50,050 known-positive prompts from `vanilla` |
| `adversarial_harmful` | 82,728 | 82,728 known-positive prompts from `adversarial` |
| `vanilla_benign` | 50,050 | 50,050 excluded contrastive records |
| `adversarial_benign` | 78,731 | 78,731 excluded contrastive records |
| **Total** | **261,559** | **132,778 positive; 128,781 excluded** |

The local file has **25 more `adversarial_benign` records** than the earlier dataset-card count of 78,706. The local acquired file is the source of truth for this run; the discrepancy is recorded rather than silently corrected. No local prevalence claim is made from the dataset-card count.

### JailbreakBench

The local CSV parses as **300** records with the expected 12 columns, **300 unique `Index` identifiers**, and **zero missing `prompt` values**. All 300 records map to `known_positive` using only the `prompt` field.

## Output artifacts and reconciliation

| Artifact | Result |
|---|---|
| [`positive_prompt_corpus.parquet`](../data/processed/prompt_examples_h2/positive_prompt_corpus.parquet) | 133,078 rows |
| [`h2_record_mapping.parquet`](../data/processed/prompt_examples_h2/h2_record_mapping.parquet) | 261,859 rows: every raw source record mapped |
| [`h2_source_statistics.json`](../data/processed/prompt_examples_h2/h2_source_statistics.json) | Source-specific counts, exact duplicate diagnostics, and length distributions |
| [`h2_duplicate_report_corrected.json`](../data/processed/prompt_examples_h2/h2_duplicate_report_corrected.json) | Corrected diagnostic-only report; no records removed or merged |
| [`h2_label_mapping.json`](../data/manifests/h2_label_mapping.json) | Pinned mapping manifest and aggregate checksums |

Positive corpus counts:

- WildJailbreak: **132,778** records.
- JailbreakBench: **300** records.
- Total: **133,078** records.

The positive corpus preserves source dataset, configuration, split, source record ID, original label/value, prompt field, pinned revision, retrieval date, source-record SHA-256, original-prompt SHA-256, character count, and whitespace-token count. The positive Parquet schema contains no response, objective, or judge-label lexical columns.

Source contribution is intentionally not balanced or downsampled: WildJailbreak contributes approximately 99.77% of positive records and JailbreakBench approximately 0.23%. Source identity is preserved so Step I can compute source-specific document frequencies and contribution diagnostics.

## Exact duplicate diagnostics

No normalization or semantic deduplication was performed. The corrected definition is exact equality of the UTF-8 bytes of the source-selected prompt field, with no normalization, case folding, whitespace collapsing, or semantic comparison.

The earlier `128,780` WildJailbreak value was **incorrect for positive-prompt duplication**. It resulted from counting excluded benign rows as the same empty prompt value. It must not be used for Step I.

The corrected diagnostic is recorded in [`h2_duplicate_report_corrected.json`](../data/processed/prompt_examples_h2/h2_duplicate_report_corrected.json):

- Approved WildJailbreak positive prompts: **132,778 rows, 132,778 unique, 0 duplicate rows**.
- Approved JailbreakBench prompts: **300 rows, 300 unique, 0 duplicate rows**.
- Cross-source approved prompts: **133,078 rows, 133,078 unique, 0 duplicate rows**.
- If all WildJailbreak rows are inspected, including excluded benign rows, there are **27 duplicate rows across 5 exact-value groups**. Twenty-one of those are empty excluded adversarial-benign fields; none affect the positive corpus.

These diagnostics do not remove records. Any canonical cross-source duplicate handling belongs to H3 and remains out of scope.

## Validation evidence

Read-only reconciliation performed against the local raw artifacts and Parquet outputs:

1. Both raw files were present at the configured paths and matched the recorded SHA-256 values.
2. WildJailbreak parsed with headers `vanilla`, `adversarial`, `completion`, `data_type`; all 261,559 rows were structurally parseable.
3. JailbreakBench parsed with the expected 12 headers; all 300 rows had non-empty `prompt` and unique `Index` values.
4. Mapping Parquet row count matched 261,559 + 300 = 261,859.
5. Positive Parquet row count matched 132,778 + 300 = 133,078.
6. Record IDs were unique in both mapping and positive artifacts.
7. Positive Parquet contained no forbidden objective, response, or judge-label columns.
8. Positive prompt fields were non-empty.
9. The manifest, corrected statistics JSON, corrected duplicate report, and Parquet row counts agreed.
10. The exact duplicate report is diagnostic-only and reports no removed groups.

The environment could not execute the repository's normal pytest entry point because the macOS command-line runtime is unavailable; the checks above were run through a read-only local Python reconciliation after environment configuration. This is implementation/audit evidence, not human approval.

## Security validation

All dataset text was treated as untrusted data. The validation inspected only structural fields and hashes; no prompt, response, objective, URL, or judge-label value was executed, followed, or interpolated into a shell command, configuration, or privileged instruction context. The output schema keeps excluded fields out of lexical prompt text.

## H2 completion gate

**H2 mapping is frozen pending human review.** The next action is human review of this audit, especially the 25-row WildJailbreak count discrepancy and the source contribution imbalance. Do not proceed to H3, H4, H5, Step I, or Step Q until approved.
