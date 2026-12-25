# Independent Step H5 Verification

Status: **PASS**

This verifier reads the saved H4/H5 artifacts directly and does not call the H5
embedding pipeline. It validates the matrix-to-chunk mapping, hashes, shape,
dtype, finite values, L2 norms, text hashes, source counts, and manifest-recorded
cache/configuration safeguards.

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

H5 verification result: **PASS**.
