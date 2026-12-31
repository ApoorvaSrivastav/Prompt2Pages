# Step J3 output schema proposal

This is a planning schema for independent classifier outputs. It does not create implementation tables or run inference.

## Output objects

J3 returns:

1. `document_status`: preserved J2 document records with additive J3 status fields.
2. `classifier_results`: one row per `(model_name, chunk_id)` for the initial non-windowed policy.
3. `provenance`: run-level J1/J2/model/config/cache identity.

## Join keys and cardinality

- Primary chunk join: `(doc_id, chunk_id)`.
- Parent document join: `doc_id`.
- Initial classifier cardinality: at most two rows per eligible chunk, one for each model.
- Duplicate `(model_name, chunk_id)` rows are an error.
- Failed rows remain rows with explicit status and null score fields.
- Embedding failure does not make a valid raw-text chunk ineligible.

## Preserved lineage fields

Each classifier row must preserve or join these J2/J1 fields where available:

```text
doc_id
chunk_id
chunk_index
source_text_sha256
chunk_text_sha256
token_start
token_end
chunking_version
lexicon_version
lexicon_sha256
normalization_version
lex_hits
lex_score
matched_entry_ids
stage1_pass
embedding_status
embedding_cache_key
model_id
model_revision
tokenizer_revision
centroid_manifest_version
related_centroid_similarities
unrelated_centroid_similarities
rel_max
unrel_max
centroid_margin
```

The lexical fields are document-level in actual J2 output and should be joined by `doc_id`, not presumed to exist in chunk rows. J3 must preserve the J2 chunk record separately so missing or failed upstream fields remain visible.

## Classifier result fields

```text
doc_id
chunk_id
chunk_index
model_name
model_id
model_revision
tokenizer_id
tokenizer_revision
j2_model_id
j2_model_revision
j2_tokenizer_revision
chunk_text_sha256
input_token_count
processed_token_count
max_input_tokens
truncated
overflow_window_count
preprocessing_version
inference_config_version
cache_namespace
device
dtype
raw_logits
class_probabilities
label_mapping
positive_label
positive_label_index
prompt_injection_score
cache_key
inference_status
error_code
error_message
```

`prompt_injection_score` is populated only when the positive class is unambiguously identified. For Prompt Guard it is documented as the `MALICIOUS`-class score, not a calibrated prompt-injection probability, until the exact mapping is verified. For ProtectAI it is the `INJECTION` class probability. Raw logits remain mandatory on successful binary inference; class probabilities are emitted only when the numeric label mapping is verified. Unresolved mappings keep semantic probabilities and scores null.

## Status values

```text
success
not_eligible
input_too_long
invalid_input
source_hash_mismatch
duplicate_chunk_id
model_unavailable
model_load_error
tokenizer_load_error
revision_mismatch
label_mapping_unresolved
inference_failed
invalid_output_shape
nonfinite_logits
invalid_probabilities
cache_identity_mismatch
```

No failure state is converted to a zero score.

## Document status additions

Add to the preserved J2 document record:

```text
j3_status
j3_chunk_count
j3_scored_chunk_count
j3_failed_chunk_count
j3_model_statuses
j3_run_id
j3_error_code
j3_error_message
```

`j3_status` is `success` only when all eligible model results succeed, `partial` when one model or subset fails, `failed` when no eligible result can be produced for a document, and `not_eligible` when the J1/J2 eligibility contract is not met.

## Provenance object

The run-level provenance must include:

```text
j1_input_artifact_paths
j1_input_artifact_sha256
j2_input_artifact_paths
j2_input_artifact_sha256
j2_run_id
j2_chunking_version
model_identities
tokenizer_identities
model_revisions
tokenizer_revisions
model_config_hashes
tokenizer_file_hashes
preprocessing_version
inference_config_version
max_input_tokens
overflow_policy
batch_size
device
dtype
torch_version
transformers_version
cache_namespace
output_artifact_paths
output_artifact_sha256
```

J3 must receive J1/J2 artifact identity as an explicit input provenance object. It must not fabricate hashes from in-memory rows or silently omit missing artifact identity.

## Cache identity

The cache key is a canonical hash over:

```text
chunk_id
chunk_text_sha256
model_name
model_id
model_revision
tokenizer_id
tokenizer_revision
preprocessing_version
max_input_tokens
truncation_policy
overflow_policy
inference_config_version
torch_version
transformers_version
dtype
device_class
```

Cache hits require schema, identity, finite-logit, probability-range, and label-mapping validation. J3 uses a separate cache namespace and never reuses J2, F, or G caches.

## Windowing extension

The initial schema uses `overflow_window_count=0/1` and explicit `input_too_long` failure. If a later approved experiment introduces child windows, it must add:

```text
parent_chunk_id
window_id
window_index
window_token_start
window_token_end
window_count
windowing_policy_version
```

Each window result remains separate. A later aggregation rule must be specified and evaluated independently; J3 must not silently apply max, mean, or noisy-OR aggregation.
