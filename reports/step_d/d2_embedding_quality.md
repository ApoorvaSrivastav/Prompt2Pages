# D2 — Embedding quality and diversity audit

## Scope

Inputs: `data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet`, D1 manifest `data/processed/seed_embeddings/seed-embeddings-d1-r1-20261224/manifest.json`. D1 and C5 artifacts were treated as read-only.

## Integrity

Overall result: **PASS**

| Check | Result | Detail |
|---|---|---|
| vector_count | PASS | expected=2606, found=2606 |
| embedding_dimension | PASS | expected=384, found=384 |
| finite_values | PASS | all embedding values are finite |
| unit_norms | PASS | max_norm_error=1.1920928955078125e-07 |
| metadata_row_count | PASS | expected=2606, found=2606 |
| unique_chunk_ids | PASS | metadata chunk IDs are unique and non-null |
| metadata_rows | PASS | embedding_row is contiguous and ordered |
| metadata_schema | PASS | missing=[] |
| chunk_id_alignment | PASS | aligned_rows=2606 |
| parent_document_references | PASS | all metadata doc_id values occur in C5 document_id |
| chunk_text_alignment | PASS | metadata text hashes match ordered C5 text |

## Source diversity

| Source | Chunks | Documents | Contribution | Min | Mean | Median | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| GitHub | 395 | 30 | 15.16% | 1 | 13.17 | 6.00 | 70 |
| LessWrong | 596 | 40 | 22.87% | 2 | 14.90 | 11.50 | 47 |
| arXiv | 1615 | 32 | 61.97% | 18 | 50.47 | 45.50 | 145 |

## Duplicate and similarity candidates

Candidate pairs reported: **1203**. Fixed thresholds: near-duplicate cosine ≥ `0.995`, high-similarity cosine ≥ `0.95`. No candidates were removed.

## Distribution

Pairwise cosine sample: seed `20261224`, rows `512`, pairs `130816`.
Overall sampled cosine summary: `{"count": 130816, "max": 0.9715956449508667, "mean": 0.8608699624099515, "median": 0.8609035015106201, "min": 0.7489267587661743, "p01": 0.8036946207284927, "p05": 0.8205680698156357, "p25": 0.8450218141078949, "p75": 0.8763960003852844, "p95": 0.9011058956384659, "p99": 0.9224811762571334, "std": 0.02441239400740609}`.

## Limitations

Similarity candidates are audit signals, not semantic labels. Exact duplicate text uses whitespace-normalized text. Pairwise distribution statistics use the fixed reproducible sample recorded in the statistics JSON; they are not population estimates. Thresholds are fixed audit thresholds and were not tuned.
