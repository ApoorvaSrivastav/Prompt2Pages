# Step J3 classifier inference technical specification

## Scope and non-goals

J3 runs two frozen raw-text classifiers on the chunks produced by J2:

1. Meta Llama Prompt Guard 2 86M.
2. ProtectAI DeBERTa prompt-injection-v2.

J3 produces detection signals only. It does not assign the project taxonomy,
fit weights, select thresholds, aggregate to documents, or access the A3
evaluation corpus. Prompt Guard 2 22M is explicitly out of scope for J3.

The classifiers operate on raw chunk text. They do not consume E5 embeddings
and must not receive the `passage: ` E5 prefix.

## Model identities and research constraints

The implementation must freeze the exact Hugging Face model revision and
tokenizer revision for each model before the first J3 run. Floating `main`
references are forbidden. The revision, model card URL, resolved config hash,
tokenizer files hash, and model files hash must be recorded in the run manifest.

### Prompt Guard 2 86M

- Model ID: `meta-llama/Llama-Prompt-Guard-2-86M`.
- Task: binary `benign` / `malicious` classification.
- Output feature: probability of the `malicious` class, preserving raw logits
  and the model's `id2label` mapping.
- Maximum model context: 512 tokens.
- Expected input: raw chunk text, without an E5 prefix.
- The model card describes both injection and jailbreak detection, but the
  score remains a detection signal, not a human taxonomy label.
- Access may require acceptance of the Meta Llama 4 community license. Failure
  to access the model is an explicit environment failure, not a fallback to
  another Prompt Guard variant.

### ProtectAI DeBERTa

- Model ID: `protectai/deberta-v3-base-prompt-injection-v2`.
- Task: binary label `0` benign / `1` injection-detected.
- Output feature: probability of label `1`, preserving raw logits and the
  model's `id2label` mapping.
- Maximum input: 512 tokenizer tokens.
- Expected input: raw chunk text, without an E5 prefix.
- The model card states that it targets English prompt injection and does not
  detect jailbreak attacks reliably. This limitation must be recorded in J3
  documentation and must not be hidden by a generic `classifier_score` name.
- The model card is marked archived; the exact frozen revision is therefore
  especially important.

## Input contract

J3 consumes the `J2Output` document and chunk records:

- Preserve every J2 document record and every J2 chunk record in output order.
- A chunk is classifier-eligible when it has a non-empty string
  `chunk_text`, a stable `doc_id`, a stable `chunk_id`, and a successful J2
  chunking status. Classifier inference is independent of E5 embedding success;
  a chunk with a valid text record but failed embedding may still be scored.
- Chunks without valid text or lineage remain in the output with explicit
  `not_eligible` or `failed_input` states.
- J2 records rejected by Stage 1 or failed before chunk creation are retained
  in document output and receive `j3_status=not_eligible`.
- No source document is reopened by J3; `chunk_text` and its J2
  `chunk_text_sha256` are the authoritative inference input.

Before inference, each adapter must tokenize with its own tokenizer and verify
that the raw text fits its 512-token limit. J3 must not silently truncate.
Overflow produces `OVERFLOW` for that model, with token count and limit
recorded. The other model may still run, and the document receives a partial
status rather than a fabricated zero score.

## Adapter design

Create one common adapter protocol and two model-specific implementations.
The protocol should expose:

```text
load(config) -> LoadedClassifier
score(texts, batch_context) -> list[ClassifierResult]
identity() -> ClassifierIdentity
```

Use `AutoTokenizer` and `AutoModelForSequenceClassification` with explicit
revision arguments. Set evaluation mode and inference-only execution. The
adapter must normalize model outputs without assuming label IDs: resolve the
positive class by the frozen `id2label` mapping and reject an ambiguous or
missing mapping.

Each adapter must preserve:

- raw logits in model output order;
- `id2label` and `label2id` mappings;
- positive label name and index;
- positive probability derived from the same logits;
- tokenizer token count before inference;
- `max_length=512`, `truncation=False`, and padding policy;
- model/tokenizer IDs and revisions;
- device, torch version, dtype, and adapter version.

Batching must be deterministic and must preserve input order. A batch failure
must be split or retried deterministically so one bad input does not silently
erase other results. If recovery is not possible, every affected chunk gets an
explicit failure record.

## Output schema

J3 should return separate document and chunk tables, plus a run manifest.

### Chunk classifier record

Required fields:

```text
doc_id
chunk_id
chunk_index
chunk_text_sha256
classifier_name                 # prompt_guard_2_86m or protectai_deberta_v2
classifier_status               # success, overflow, failed_input, failed_inference, not_eligible
classifier_model_id
classifier_model_revision
classifier_tokenizer_revision
classifier_adapter_version
token_count
max_input_tokens
truncated                       # always false for success; never silently true
raw_logits                      # ordered float list, null on failure
label_mapping                   # serialized id2label mapping
positive_label
positive_label_index
positive_probability            # null on failure
predicted_label
cache_key
error_code
error_message
```

`positive_probability` is a signal only. It must not be called a calibrated
probability or converted to a pass/fail decision in J3.

### Document J3 status record

Required additive fields on the preserved J2 document record:

```text
j3_status                       # success, partial, failed, not_eligible
j3_chunk_count
j3_scored_chunk_count
j3_failed_chunk_count
j3_classifier_names
j3_model_revisions
j3_run_id
j3_error_code
j3_error_message
```

J3 must not compute document maxima yet; those belong to J4. Any future
aggregation must be able to join by `(classifier_name, chunk_id)` without
reconstructing text.

## Cache and restartability

The cache key must hash a canonical identity containing:

- `chunk_id` and `chunk_text_sha256`;
- classifier name and model ID;
- model and tokenizer revisions;
- tokenizer max length and no-truncation policy;
- positive-label mapping;
- adapter implementation version;
- torch/transformers inference-relevant versions;
- dtype and device class.

Cache hits are accepted only after validating the complete record schema,
identity, model revision, text hash, raw-logit length, finite values, and
probability range. A cache hit with a mismatch is invalidated explicitly and
recomputed. Outputs must be written in deterministic input order; reruns must
not append duplicate chunk rows.

## Failure semantics

The following conditions must never become zero scores:

- model or tokenizer unavailable;
- gated-model access denied;
- revision mismatch;
- missing positive label mapping;
- invalid input text or lineage;
- tokenizer overflow;
- model inference exception;
- non-finite logits or probabilities;
- cache identity mismatch.

Use stable error codes such as `MODEL_LOAD_ERROR`, `REVISION_MISMATCH`,
`LABEL_MAPPING_ERROR`, `INVALID_INPUT`, `OVERFLOW`, `INFERENCE_ERROR`,
`NONFINITE_OUTPUT`, and `CACHE_IDENTITY_MISMATCH`.

## Provenance manifest

The J3 manifest must record:

- J2 input artifact paths and SHA-256 hashes;
- J2 chunking version and source text/chunk hash contract;
- both classifier identities and exact revisions;
- model/tokenizer/config/tokenizer-file hashes;
- adapter version and source code version/hash;
- Python, torch, transformers, and tokenizer-library versions;
- device, dtype, batch size, worker count, and seed;
- truncation and overflow policy;
- input, success, overflow, failed, and not-eligible counts per classifier;
- output paths and SHA-256 hashes;
- restart/cache statistics;
- explicit limitations, including ProtectAI's English/injection scope and
  Prompt Guard's malicious-intent scope.

## Implementation files for J3

The implementation phase should add only:

- `src/prompt2pages/data/step_j3_classifier_inference.py` — adapters,
  validated configuration, cache identity, batch inference, schemas, and
  failure handling.
- `configs/step_j3_classifiers.yaml` — frozen model IDs, revisions, tokenizer
  limits, batching, device, dtype, and cache/output configuration.
- `tests/test_step_j3_classifier_inference.py` — mocked tokenizer/model tests
  for label mapping, logits/probabilities, overflow, failures, cache identity,
  deterministic ordering, restartability, and preservation of J2 records.
- `docs/step_j3_classifier_inference.md` — implementation/run report after
  inference is actually executed.

No J3 implementation or model download is part of this planning step.

## Acceptance tests before real inference

1. Mock both adapters and verify identical input text produces deterministic
   records and cache keys.
2. Verify positive-class extraction from each model's actual frozen label map;
   reject swapped or incomplete mappings.
3. Verify raw logits are preserved and probabilities are finite in `[0, 1]`.
4. Verify a 512-token input succeeds and a 513-token input is `OVERFLOW` with
   no truncation.
5. Verify one model can fail while the other succeeds on the same chunk.
6. Verify J2 failed/rejected documents remain present and are never converted
   to classifier zeros.
7. Verify duplicate chunk IDs, changed text hashes, changed revisions, and
   changed tokenizer policy invalidate cache reuse.
8. Verify restart produces byte-equivalent ordered outputs and no duplicates.
9. Verify no model-loading test requires network access; integration loading is
   a separate explicitly approved check after revisions and access are frozen.

J3 is ready for implementation only after the two exact model revisions are
recorded and the focused J1/J2 contract-test discrepancies are resolved or
explicitly accepted by the project owner.
