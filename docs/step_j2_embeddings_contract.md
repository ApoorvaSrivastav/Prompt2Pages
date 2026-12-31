# Step J2 chunking, embeddings, and centroid similarity contract

J2 consumes complete J1 results plus caller-provided source records. It does
not select a population and does not access the historical 1k or sealed A3
corpora implicitly.

## Frozen configuration

- Model: `intfloat/e5-small-v2`
- Model/tokenizer revision: `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- Prefix: `passage: `
- Complete input limit: 512 tokens, including special tokens and prefix
- Content overlap: 64 tokens
- Embeddings: float32, 384 dimensions, row-wise L2 normalized
- Chunking version: `j2-e5-small-v2-v1`

The historical 1k artifacts used a separate `chunk_size: 500` configuration.
J2 does not reuse that setting. It calls the existing tokenizer-aware
`chunk_document` implementation with no fixed source window and uses the
actual tokenizer to shrink each candidate until the complete prefixed input is
at most 512 tokens.

## Eligibility and document status

Only J1 records with `status == "success"` and `stage1_pass is True` are
chunked or embedded. All J1 records remain in `document_status`, unchanged
except for additive J2 fields. Missing, duplicate, invalid, or hash-mismatched
source records produce explicit J2 failures.

## Chunk records

Each successful chunk record contains the document and chunk IDs, exact chunk
text and hashes, character offsets, tokenizer token span, chunking version,
cache identity, model/tokenizer provenance, embedding status, full related and
unrelated centroid similarity vectors, `rel_max`, `unrel_max`, and
`centroid_margin`. Failed chunks remain as records with null similarity fields
and explicit error fields.

Embedding arrays are returned separately in `J2Output.embeddings`; each
successful chunk contains `embedding_row` for exact mapping.

## Centroids

`load_frozen_centroids` reads the authoritative G7 manifest and dynamically
loads the related and unrelated centroid counts. It validates the manifest
status, all three relevant artifact hashes, dimensions, dtype, finiteness, and
L2 norms. It never refits or modifies centroids.

## Public API

- `load_frozen_centroids(root, manifest_path=None)`
- `load_frozen_e5_tokenizer(config=J2Config())`
- `load_frozen_e5_model(config=J2Config(), device="cpu")`
- `embedding_cache_key(...)`
- `process_j2(j1_results, source_records, tokenizer, model, centroids, config)`

J3 should consume `J2Output.chunk_records` with `embedding_status ==
"success"`, preserve the chunk text, IDs, hashes, embedding row, centroid
features, and all model/chunking provenance, and retain failed/unembedded
records for auditability.
