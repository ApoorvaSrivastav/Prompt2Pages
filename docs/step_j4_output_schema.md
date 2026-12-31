# J4 output schema

Each `J4Output.document_features` row is keyed by `doc_id` and sorted by that
key. The row contains the following groups:

| Group | Fields |
| --- | --- |
| Eligibility/status | `j4_eligible`, `j4_status`, `j1_status`, `j1_error_code`, `j1_error_message` |
| Lexical | `lex_hits`, `lex_score`, `matched_entry_ids`, `stage1_pass`, `lexicon_version`, `lexicon_sha256`, `normalization_version` |
| Embedding | `embedding_status`, `rel_max`, `unrel_max`, `centroid_margin`, `rel_max_chunk_id`, `unrel_max_chunk_id`, `embedding_eligible_chunk_count`, `embedding_successful_chunk_count`, `embedding_failed_chunk_count`, `embedding_coverage` |
| ProtectAI | `protectai_status`, `protectai_max`, `protectai_max_chunk_id`, `protectai_eligible_chunk_count`, `protectai_successful_chunk_count`, `protectai_failed_chunk_count`, `protectai_coverage`, `protectai_model_id`, `protectai_model_revision`, `protectai_tokenizer_revision` |
| Prompt Guard 2 | `pg2_status`, `pg2_max`, `pg2_max_chunk_id`, `pg2_eligible_chunk_count`, `pg2_successful_chunk_count`, `pg2_failed_chunk_count`, `pg2_coverage`, `pg2_model_id`, `pg2_model_revision`, `pg2_tokenizer_revision` |

The feature vector is exactly:
`lex_hits`, `lex_score`, `rel_max`, `unrel_max`, `centroid_margin`,
`protectai_max`, and `pg2_max`. Status, coverage, provenance, and contributing
chunk fields are traceability metadata and are not combined into a score.

`J4Output.provenance` records the aggregation version, caller-supplied input
artifact identities, tie-breaking rule, and feature-vector definition.
`J4Output.reconciliation` records source and output counts, duplicate-key
checks, missing-join checks, failed J1 records, and partial-success documents.
