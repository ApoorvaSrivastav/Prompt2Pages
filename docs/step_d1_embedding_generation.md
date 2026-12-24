# Step D1 — Frozen seed-chunk embeddings

Step D1 embeds every frozen Step C5 chunk exactly once. It does not create
labels, centroids, clusters, lexicons, or a classifier.

## Frozen inputs and method

The input is `data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet`
with manifest `data/manifests/seed-chunking/seed-chunks-c5-r1-20261224.json`.
Rows are sorted by `document_id`, `chunk_index`, and `chunk_id`. The model is
`intfloat/e5-small-v2` at revision
`ffb93f3bd4047442299a41ebb6fa998a38507c52`; each input is prefixed with
`passage: `, encoded in configurable batches, and row-normalized to unit L2
norm. The stored chunk text is not changed.

## Reproduction

```sh
uv run run-seed-embeddings --batch-size 32 --device cpu
```

The default run ID is `seed-embeddings-d1-r1-20261224`. The output directory
contains `embeddings.npy`, `chunk_metadata.parquet`, `diversity_report.json`,
`manifest.json`, and validated per-batch cache files under `batches/`.

## Validation and provenance

The generator validates the frozen input manifest and Parquet checksum, exact
row count, unique IDs, stable row mapping, matrix shape `(2606, 384)`, finite
values, and unit norms. Metadata preserves `chunk_id`, parent `doc_id`, source
family, token count, chunk index, chunking run ID, and an exact text hash.
The manifest records input/output SHA-256 checksums, model/tokenizer revision,
configuration hash, device, batch size, code revision, and cache reuse counts.

Interrupted runs reuse only batch files whose identity, row count, checksum,
shape, finiteness, and normalization validate. A completed compatible run is
returned as a cache hit. Incompatible completed runs are refused.

The diversity report gives source-family counts, unique parent-document counts,
the full chunks-per-document mapping and summary distribution, plus exact
whitespace-normalized text duplicate candidates. These diagnostics do not
downsample or rebalance the embedding matrix.

## Limitations

This step depends on the pinned model being available in the local
SentenceTransformers/Hugging Face cache or on a permitted model download. The
default device is CPU. The near-duplicate diagnostic is conservative: it
reports exact normalized-text duplicates and does not claim semantic
near-duplicate detection. Human labels and downstream centroid construction
are intentionally outside this step.
