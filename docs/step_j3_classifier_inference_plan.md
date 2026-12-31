# Step J3 classifier inference implementation plan

## Status and scope

**Planning status: READY_WITH_OPEN_DECISIONS.** This document defines the implementation boundary for independent chunk-level inference. It does not implement J3, download either classifier, or run inference.

The decision closure and output schema are recorded separately in [step_j3_decision_register.md](./step_j3_decision_register.md) and [step_j3_output_schema_proposal.md](./step_j3_output_schema_proposal.md).

J3 consumes J2 chunk records and produces one independent classifier result per eligible chunk per model for later J4 aggregation. It must not change J1 lexical decisions, J2 chunking or E5 embeddings, G7 centroids, or frozen F/G/I artifacts.

## Verified upstream interfaces

### J1 document result

`step_j1_lexical_filter.py` returns one record per input document with:

```text
doc_id, status, lexicon_version, lexicon_sha256, normalization_version,
lex_hits, lex_score, matched_entry_ids, stage1_pass, error_code, error_message
```

Only `status == "success"` and `stage1_pass is True` documents are eligible for J2/J3 processing. Failed J1 records use null lexical values and explicit error fields.

### J2 document records

`J2Output.document_status` preserves the J1 fields and adds:

```text
j2_status, j2_error_code, j2_error_message, source_text_sha256,
chunk_count, embedded_chunk_count, j2_model_revision,
j2_tokenizer_revision, j2_chunking_version, j2_centroid_manifest_version
```

### J2 chunk records

The actual J2 chunk record contains:

```text
doc_id, chunk_id, chunk_index, chunk_text, source_text_sha256,
chunk_text_sha256, token_start, token_end, start_offset, end_offset,
token_count, chunking_version, embedding_status, embedding_row,
embedding_dimension, embedding_dtype, embedding_normalized,
embedding_cache_key, model_id, model_revision, tokenizer_revision,
centroid_manifest_version, related_centroid_similarities,
unrelated_centroid_similarities, rel_max, unrel_max, centroid_margin,
error_code, error_message
```

J2 chunk records also retain explicit failed-embedding or failed-similarity rows. The lexical fields (`lexicon_version`, `lexicon_sha256`, `normalization_version`, `lex_hits`, `lex_score`, `matched_entry_ids`, and `stage1_pass`) are preserved on J2 document records, but are **not currently copied into each J2 chunk record**. J3 must either carry a document-level foreign-key join or explicitly copy these fields as additive output fields; it must not claim they are already present in the J2 chunk schema.

The existing contracts are [step_j1_lexical_filter_contract.md](./step_j1_lexical_filter_contract.md) and [step_j2_embeddings_contract.md](./step_j2_embeddings_contract.md).

## Classifier model investigation

### Prompt Guard 2 86M

Authoritative repository: `meta-llama/Llama-Prompt-Guard-2-86M`.

Verified metadata identifies `DebertaV2ForSequenceClassification`, the Transformers `AutoTokenizer`/`AutoModelForSequenceClassification` loading path, and a text-classification pipeline. The model card defines binary `benign` / `malicious` classification, with “malicious” meaning an explicit attempt to override prior instructions. It reports a 512-token context window and says longer inputs should be segmented. It does not define a calibrated probability or a project-specific threshold.

The current Hugging Face API reports candidate `main` revision `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` and marks the repository as manually gated. The repository has **no existing project pin**. This SHA is therefore a candidate pin recorded at planning time, not a frozen project decision.

Important label issue: the API metadata reports the architecture but does not provide `id2label`/`label2id`. The model card uses the `MALICIOUS` label in its example, while a repository discussion reports the missing mapping. J3 must not assume that class index 1 is malicious. At implementation time, after access and download, inspect the exact revision's config and model output metadata; if the mapping remains absent, block inference until the project owner explicitly approves and records the mapping in the J3 configuration and manifest.

### ProtectAI DeBERTa prompt-injection-v2

Authoritative repository: `protectai/deberta-v3-base-prompt-injection-v2`.

Verified metadata identifies `DebertaV2ForSequenceClassification` with the Transformers `AutoTokenizer`/`AutoModelForSequenceClassification` path. The model config reports:

```text
id2label: {"0": "SAFE", "1": "INJECTION"}
label2id: {"SAFE": 0, "INJECTION": 1}
max_position_embeddings: 512
torch_dtype: float32
```

The model is binary, and the prompt-injection signal is the probability of class `INJECTION` (index 1), calculated from preserved raw logits. The model card describes English prompt-injection detection, not reliable jailbreak detection, and warns about false positives on system prompts.

The current Hugging Face API reports candidate `main` revision `90c9989b1a342275dd0d1a95aad283c04e075671`. The repository has **no existing project pin**. Pin this SHA only after recording a fresh API/file-manifest check at implementation time.

## Proposed J3 architecture

Add one module: `src/prompt2pages/data/step_j3_classifier_inference.py`.

It should contain:

1. `J3Config` — model IDs, exact revisions, tokenizer revisions, max length, preprocessing version, no-truncation policy, batch size, device, dtype, cache namespace, and output version.
2. `ClassifierIdentity` — resolved model/tokenizer/config/file hashes and label mapping.
3. `ClassifierResult` — one normalized result for one model and one chunk.
4. `ClassifierAdapter` protocol:

   ```text
   load(config) -> LoadedClassifier
   validate_identity() -> ClassifierIdentity
   score_batch(texts) -> list[RawClassifierOutput]
   ```

5. `PromptGuard86MAdapter` and `ProtectAIDebertaAdapter` — independent `AutoTokenizer` and `AutoModelForSequenceClassification` adapters.
6. `process_j3(j2_documents, j2_chunks, adapters, config)` — eligibility, deterministic batching, independent failure handling, cache reuse, and output assembly.
7. Cache helpers using a J3-specific namespace and rejecting mismatched identities.

The two adapters must be invoked independently. A Prompt Guard load or batch failure must not prevent ProtectAI results, and vice versa.

## Eligibility and preprocessing

A chunk is classifier-eligible when:

- its parent J1/J2 document has `status == "success"` and `stage1_pass is True`;
- J2 created a valid chunk record;
- `doc_id` and `chunk_id` are non-empty stable identifiers;
- `chunk_text` is a non-empty string;
- `chunk_text_sha256` matches the raw chunk text.

`embedding_status` does **not** gate J3. A valid raw-text chunk with a failed J2 embedding remains eligible for both classifiers.

Each model receives the original J2 `chunk_text` only. Do not add the E5 `passage: ` prefix, lexical signals, centroid features, or embedding vectors. No normalization beyond the frozen J2 text is permitted. Empty, missing, or hash-mismatched text receives an explicit J3 failure result.

Each adapter tokenizes with its own tokenizer before inference. Use `truncation=False` for the first J3 implementation and reject an input whose token count exceeds 512 with `OVERFLOW`. Do not silently truncate.

Although Prompt Guard's card recommends segmenting longer inputs, J2 already defines chunk lineage and J3 is required to emit one result per chunk per model. Automatic sub-windowing would require a documented child-window schema and aggregation rule. The recommended initial policy is explicit overflow failure. Supporting overflow windows is an unresolved decision, not implicit behavior.

## Proposed output contract

Return separate document-status and classifier-result records. Preserve all J2 records unchanged and add J3 status fields rather than replacing upstream fields.

### Classifier result

One row per `(chunk_id, model_name)`:

```text
doc_id, chunk_id, chunk_index, source_text_sha256, chunk_text_sha256,
token_start, token_end, chunking_version, lexicon_version, lexicon_sha256,
normalization_version, lex_hits, lex_score, matched_entry_ids, stage1_pass,
embedding_status, embedding_cache_key, centroid_manifest_version,
related_centroid_similarities, unrelated_centroid_similarities, rel_max,
unrel_max, centroid_margin, model_name, model_id, model_revision,
tokenizer_id, tokenizer_revision, input_token_count, processed_token_count,
truncated, overflow_window_count, preprocessing_version,
inference_config_version, raw_logits, class_probabilities, label_mapping,
positive_label, positive_label_index, prompt_injection_score, cache_key,
inference_status, error_code, error_message
```

`prompt_injection_score` is populated only when the positive class is unambiguously identified. For Prompt Guard it should be documented as the `MALICIOUS`-class score, not a calibrated prompt-injection probability, until the exact mapping is verified. For ProtectAI it is the `INJECTION` class probability. Raw logits and all class probabilities remain mandatory on successful binary inference.

### Document status

Add these fields to each preserved J2 document record:

```text
j3_status, j3_chunk_count, j3_scored_chunk_count, j3_failed_chunk_count,
j3_model_statuses, j3_run_id, j3_error_code, j3_error_message
```

J3 does not compute document maxima, thresholds, sampling bands, or combined features. Those are J4/J5 responsibilities.

## Cache identity and reproducibility

Use a separate J3 cache namespace. The canonical cache identity must include:

```text
chunk_id, chunk_text_sha256, model_name, model_id, model_revision,
tokenizer_id, tokenizer_revision, preprocessing_version, max_input_tokens,
truncation_policy, overflow_policy, inference_config_version, torch_version,
transformers_version, dtype, device_class
```

Cache validation must also check raw-logit length, label mapping, finite values, probability range, and output schema. Any identity mismatch is an explicit cache miss; never reuse J2, F, or G caches.

## Failure taxonomy

Use explicit non-score states; never convert failures to zero:

```text
NOT_ELIGIBLE, INVALID_INPUT, SOURCE_HASH_MISMATCH, DUPLICATE_CHUNK_ID,
MODEL_ACCESS_ERROR, MODEL_LOAD_ERROR, TOKENIZER_LOAD_ERROR, REVISION_MISMATCH,
LABEL_MAPPING_ERROR, OVERFLOW, INFERENCE_ERROR, INVALID_OUTPUT_SHAPE,
NONFINITE_LOGITS, INVALID_PROBABILITIES, CACHE_IDENTITY_MISMATCH
```

The two model result rows must be independent, so one may be `INFERENCE_ERROR` while the other is `success` for the same chunk.

## Runtime and hardware feasibility

Verified in the repaired project environment:

- Python `3.11.18` is executable.
- PyTorch `2.15.0` imports.
- Transformers `5.27.1` imports.
- CUDA is unavailable.
- Apple MPS is built and reports available.
- Neither classifier is present in the local Hugging Face cache.
- Hugging Face access was not authenticated or tested for model download.
- Prompt Guard is manually gated and requires license/access acceptance.

The model repository metadata reports approximately 1.12 GB of safetensors for Prompt Guard and 738 MB for ProtectAI. These are repository artifact sizes, not verified runtime peak-memory measurements. CPU fallback is technically available through PyTorch but is expected to be slower. The first execution strategy should be a small synthetic fixture on CPU or MPS after explicit model-access approval, followed by measurement of load time, peak memory, batch throughput, and restart behavior.

## Test plan

Create `tests/test_step_j3_classifier_inference.py` using mocked tokenizers and model outputs; ordinary tests must require no network or model download.

### Configuration and identity

- accept only Prompt Guard 2 86M, never 22M;
- verify both model IDs and exact revisions;
- reject missing or ambiguous Prompt Guard label mapping;
- verify ProtectAI `SAFE`/`INJECTION` mapping;
- reject tokenizer or config revision mismatch.

### Preprocessing and overflow

- empty and invalid text;
- input at 512 tokens;
- input above 512 tokens produces `OVERFLOW` and no score;
- no E5 prefix is added;
- original and processed token counts are recorded;
- truncation remains false.

### Inference and failures

- valid binary logits and softmax probabilities;
- finite-output and shape validation;
- model-load and tokenizer-load failures;
- per-chunk inference failure;
- Prompt Guard failure with ProtectAI success;
- ProtectAI failure with Prompt Guard success;
- both-model failure.

### Cache and lineage

- identical identity reuses a valid entry;
- changed text hash, revision, preprocessing, overflow policy, or device/dtype invalidates it;
- every result joins to exactly one J2 chunk;
- duplicate chunk IDs fail explicitly;
- J2 fields remain unchanged in preserved records;
- embedding failure does not make a valid raw-text chunk ineligible.

## Proposed implementation files

The implementation phase should add:

- `src/prompt2pages/data/step_j3_classifier_inference.py`
- `configs/step_j3_classifier_inference.yaml`
- `tests/test_step_j3_classifier_inference.py`
- `docs/step_j3_classifier_inference_report.md` after an actual run

No files in this list are being implemented in this planning task.

## Open methodological decisions

1. Confirm and freeze the exact Prompt Guard and ProtectAI SHAs at implementation time; the repository currently has no J3 model pin.
2. Resolve Prompt Guard's missing authoritative `id2label` mapping before any inference. Do not assume class index 1.
3. Decide whether initial J3 should copy J2 document lexical fields into J3 rows or represent them only through a documented document-level join.
4. Confirm whether initial J3 should hard-fail overflow or add explicit sub-window child records and a later aggregation rule.
5. Select CPU versus MPS after a synthetic performance/memory check.
6. Confirm Hugging Face access/license approval for Prompt Guard.
7. Freeze batch size, dtype, device policy, and cache/output paths in J3 configuration before inference.

## Sources consulted

- Prompt Guard 2 model card and metadata: <https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M>
- Prompt Guard 2 model API metadata: <https://huggingface.co/api/models/meta-llama/Llama-Prompt-Guard-2-86M>
- Prompt Guard label-mapping discussion: <https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M/discussions/4>
- ProtectAI model card: <https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2>
- ProtectAI model API metadata: <https://huggingface.co/api/models/protectai/deberta-v3-base-prompt-injection-v2>
- ProtectAI configuration: <https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2/blob/main/config.json>

## J3.md decision closure

| Decision | Status | Closure |
|---|---|---|
| Prompt Guard label mapping | **UNRESOLVED** | Official documentation establishes benign/malicious semantics, but candidate-revision API metadata omits `id2label`/`label2id`; no class index is assigned. |
| Model/tokenizer revisions | **PROPOSED** | The API reports existing commit SHAs and tokenizer files in each repository. They are reproducible candidate pins, not yet frozen project configuration. |
| J1/J2 provenance integration | **DECIDED** | Keep classifier rows separate, join by `(doc_id, chunk_id)`, carry J1 document provenance through a J2 document table, and preserve all J2 chunk lineage in every classifier result. |
| Overflow policy | **DECIDED** | Initial J3 uses explicit `input_too_long` failure with no silent truncation or child-window aggregation. Windowing can be introduced only as a separately versioned policy. |
| License/access | **APPROVAL REQUIRED** | Prompt Guard is manually gated under the Llama 4 Community License. ProtectAI is Apache 2.0 and not gated according to repository metadata. |

The unresolved Prompt Guard mapping blocks named malicious-probability scoring for that adapter, but does not block independent ProtectAI adapter implementation or raw-logit preservation.
