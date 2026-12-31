# Step J1 lexical filtering contract

Step J1 consumes the frozen Step I4.5 operational lexicon and emits one
document-level result for every input document. It does not modify the
lexicon, run downstream models, or access the smoke-test or evaluation
populations.

## Inputs

- `lexicon_v1.parquet` from `data/lexicon/step_i4_5_lexicon_v1_20261230/`.
- Its manifest and metadata files.
- Documents represented as mappings with `doc_id` or `document_id`, and
  `text`.

The loader validates the artifact SHA-256, manifest, metadata, required schema,
stable `lex1_` identities, exact `1.0` weights, and the frozen normalization and
matching contracts. The default expected Parquet SHA-256 is
`f4db9e7f4daaadb84dc11bd8544f9f7c45c39424e875314ec02b6d1a0895d294`.

## Matching

Matching delegates to `prompt2pages.data.step_i4_lexicon`, which reuses
`prompt2pages.data.step_i.normalize_text` and
`prompt2pages.data.step_i.lexical_tokens`. Each entry contributes at most one
hit per document. Different entries, including overlapping unigram and bigram
entries, count independently. `lex_score` is the sum of validated entry
weights. Stage 1 passes exactly when `lex_hits >= 2`.

## Output

Each result contains:

`doc_id`, `status`, `lexicon_version`, `lexicon_sha256`,
`normalization_version`, `lex_hits`, `lex_score`, `matched_entry_ids`,
`stage1_pass`, `error_code`, and `error_message`.

Successful zero-hit documents have empty matched IDs, score `0.0`, and
`stage1_pass: false`. Invalid text or matching failures have `status: failed`,
null score/decision fields, and an explicit error code. Batch filtering keeps
input order and does not drop failed documents.

## Public API

- `load_frozen_lexicon(...) -> FrozenLexicon`
- `score_document(doc_id, text, lexicon) -> dict[str, Any]`
- `filter_documents(documents, lexicon) -> list[dict[str, Any]]`

J2 must preserve all J1 fields, especially `doc_id`, `status`, lexicon
provenance, `stage1_pass`, and explicit failure fields.
