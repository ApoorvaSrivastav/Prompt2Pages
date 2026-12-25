# Step H4 — Prompt Chunking Audit

Status: **PASS — STOP FOR HUMAN REVIEW**

## Scope

This run chunks the verified H3 normalized prompt text using the frozen Step C
tokenizer and chunking behavior. It does not generate embeddings, scores,
lexicons, or perform semantic deduplication. Dataset prompt text is untrusted
data and was never executed, interpolated into commands, or included in logs.

## Frozen contract and approved H3 adaptation

- Tokenizer: `intfloat/e5-small-v2`
- Tokenizer revision: `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- Complete encoded input limit: `512` tokens
- Prefix: `passage: `
- Special tokens: included (`add_special_tokens=true`)
- Source/content-token overlap: `64`
- Synthetic ingestion namespace: `h3-canonical-479df22e16bf6db4`
- `document_id` is H3 `canonical_record_id`.
- The synthetic ingestion namespace adapts H3 canonical records to the frozen
  Step C interface; it is not an actual Step C ingestion run.

The `chunking_run_id` is derived from a canonical JSON payload containing the
full H3 input SHA-256, tokenizer identity/revision, chunking configuration,
implementation version, frozen contract version, and source-code fingerprints.

## Artifacts

- Input H3 corpus: `data/processed/prompt_examples/prompt_examples.parquet`
- Input SHA-256: `479df22e16bf6db46aadd5528ae2045f784b038fe8b3c45b98b6dbb94627513f`
- Output chunks: `data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet`
- Output SHA-256: `f0fe167a2b9d89c47bf9b0f46d74238a2c49f15cdd06c4b2cef812766874dac6`
- Manifest: `reports/step_h4_prompt_chunking_audit.md`

## Counts and distribution

- H3 input prompts: `133078`
- Total chunks: `133559`
- Rejected prompts: `0`
- Source chunk counts: `{"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249}`
- Prompts by chunk count: `{"1": 132607, "2": 463, "3": 7, "5": 1}`
- Token-count distribution: `{"count": 133559, "max": 508, "mean": 129.0534744944182, "min": 4}`

Rejected prompts are explicitly recorded in the manifest by source identity and
reason. No prompt content is included in logs or this report.

## Verification checks

| Check | Result | Detail |
|---|---|---|
| h3_input_hash | **PASS** | verified against H3 manifest |
| h3_input_count | **PASS** | 133078 |
| accepted_prompt_coverage | **PASS** | every accepted H3 prompt produced at least one chunk |
| chunk_ids_unique | **PASS** | 133559 |
| chunk_indices_contiguous | **PASS** | checked per prompt |
| token_count_limit | **PASS** | max=508 |
| synthetic_lineage_fields | **PASS** | ingestion and chunking IDs present on every chunk |
| forbidden_lexical_fields | **PASS** | only H3 normalized prompt text was chunked |

## Deterministic namespace

- Ingestion ID: `h3-canonical-479df22e16bf6db4`
- Chunking run ID: `h4-prompt-626825a48d4b3187f9172cd8`
- Chunking run hash: `626825a48d4b3187f9172cd8b762d28a1fa32058384348050e88d217f3882dd3`
- Namespace payload: recorded in the manifest without prompt text.

## Completion gate

H4 is complete only if every check above is PASS and the output hash matches the
manifest. H5 must remain stopped until this report is reviewed and approved.
