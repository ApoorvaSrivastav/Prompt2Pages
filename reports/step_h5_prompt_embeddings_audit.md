# Step H5 — E5-small-v2 Embedding Audit

Status: **PASS — STOP FOR HUMAN REVIEW**

H5 embeds only H4 `chunk_text` with the frozen `passage: ` prefix. No clustering,
lexical scoring, classification, similarity search, or near-duplicate mining was
performed. Prompt contents are untrusted data and are absent from this report.

## Configuration

- Model: `intfloat/e5-small-v2` at `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- Tokenizer revision: `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- Device/dtype: `mps:0` / `torch.float32`
- Maximum sequence length: `512`
- Batch size: `256`
- Dimension/dtype: `384` / `float32`
- Normalization: `row-wise L2`
- Library versions: `{"numpy": "2.4.6", "pandas": "3.1.2", "pyarrow": "26.0.1", "sentence-transformers": "6.3.0", "torch": "2.15.0", "transformers": "5.27.1"}`

## Counts and runtime

- H4 input hash: `f0fe167a2b9d89c47bf9b0f46d74238a2c49f15cdd06c4b2cef812766874dac6`
- H4 chunks: `133559`
- Matrix shape: `[133559, 384]`
- Source counts: `{"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249}`
- Cache hits/misses: `0` / `522` batches
- Runtime: `1973.560` seconds
- Throughput: `67.674` chunks/sec

## Verification checks

| Check | Result | Detail |
|---|---|---|
| h4_input_hash | **PASS** | H4 hash agrees with both manifests |
| matrix_manifest_hash | **PASS** | matrix hash agrees with H5 manifest |
| mapping_manifest_hash | **PASS** | mapping hash agrees with H5 manifest |
| row_count | **PASS** | H4=133559, mapping=133559, matrix=133559 |
| mapping_unique | **PASS** | chunk IDs and embedding rows are unique |
| mapping_order | **PASS** | mapping order equals explicit H4 ordering |
| matrix_shape | **PASS** | [133559, 384] |
| matrix_dtype | **PASS** | float32 |
| finite_values | **PASS** | all values finite |
| l2_norms | **PASS** | max_norm_error=1.1920928955078125e-07 |
| chunk_text_hashes | **PASS** | mapping text hashes match H4 chunks |
| no_skipped_chunks | **PASS** | mapping covers every H4 chunk exactly once |
| source_counts | **PASS** | {"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249} |
| cache_fingerprint | **PASS** | full model/configuration fingerprint recorded |
| no_truncation_recorded | **PASS** | H5 recorded no silent truncation |
| repeat_inference_tolerance | **PASS** | saved repeated-inference sample is within tolerance |

## Completion gate

Independent H5 verification: **PASS**. Downstream
clustering, centroid creation, lexical scoring, and Step I remain out of scope.
