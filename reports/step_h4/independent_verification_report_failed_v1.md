# Independent Step H4 Verification

Status: **FAIL**

Audit timestamp: `2026-12-25T07:29:12.295691+00:00`

This read-only audit independently reloaded the H3/H4 Parquet files, recomputed
hashes and lineage, re-tokenized every persisted chunk with the pinned tokenizer,
checked the frozen 512-token complete-input budget and 64-token overlap, and
re-ran the frozen chunker on a deterministic ten-prompt sample. No existing H2,
H3, or H4 artifact was modified.

## Artifacts

- H3 input: `data/processed/prompt_examples/prompt_examples.parquet`; SHA-256 `479df22e16bf6db46aadd5528ae2045f784b038fe8b3c45b98b6dbb94627513f`
- H4 chunks: `data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet`; SHA-256 `f0fe167a2b9d89c47bf9b0f46d74238a2c49f15cdd06c4b2cef812766874dac6`
- H4 manifest: `data/manifests/prompt-example-chunking/h4-prompt-chunks-v1.json`

## Counts

- H3 prompts: `133078`
- H4 chunks: `133559`
- Source chunk counts: `{"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249}`
- Prompts by chunk count: `{"1": 132607, "2": 463, "3": 7, "5": 1}`
- Token count distribution: `{"count": 133559, "max": 508, "mean": 129.0534744944182, "min": 4}`

## Verification checks

| Check | Result | Detail |
|---|---|---|
| h3_schema | **PASS** | required H3 columns present |
| h4_schema | **PASS** | required H4 columns present |
| h3_manifest_hash | **PASS** | H3 canonical hash agrees with H3 manifest |
| h4_manifest_hash | **PASS** | H4 output hash agrees with H4 manifest |
| h3_row_count | **PASS** | 133078 |
| h4_manifest_input | **PASS** | H4 input hash/count agrees with H3 |
| one_document_per_chunk | **PASS** | document_id equals canonical_record_id on every chunk |
| accepted_prompt_coverage | **PASS** | prompts=133078, H3=133078 |
| one_or_more_chunks_each | **PASS** | every H3 prompt has at least one chunk |
| chunk_id_unique | **PASS** | chunks=133559 |
| chunk_indices_contiguous | **PASS** | checked per prompt |
| synthetic_ingestion_id | **PASS** | all chunks retain approved synthetic ingestion namespace |
| chunking_run_id | **PASS** | all chunks retain deterministic chunking namespace |
| source_lineage | **PASS** | failures=0 |
| h3_normalized_hash_lineage | **PASS** | failures=0 |
| offset_substrings | **PASS** | failures=0 |
| complete_input_budget | **PASS** | failures=0 |
| source_token_counts | **FAIL** | failures=7 |
| token_boundaries | **FAIL** | failures=133559 |
| frozen_overlap | **PASS** | failures=0 |
| deterministic_real_sample | **PASS** | sample_size=10, failures=0 |
| forbidden_fields_absent | **PASS** | forbidden response/objective/judge fields absent from H4 schema |

Prompt contents were treated as untrusted data and are intentionally absent
from this report. H5 embeddings were not started.

## Conclusion

Independent H4 verification: **FAIL**. H5 remains
blocked until this report is reviewed and approved.
