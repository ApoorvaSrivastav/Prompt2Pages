# Step H6 — Revised Pipeline Compatibility Verification

Overall status: **PASS_WITH_WARNING**

Audit timestamp: `2026-12-29T11:10:43.554372+00:00`

This is a read-only integration and provenance audit. H1–H5 artifacts were not
modified, embeddings were not regenerated, and no PCA, UMAP, LEACE, clustering,
or manual review was performed.

## Authoritative artifacts

| Stage | Path | SHA-256 | Rows/shape |
|---|---|---|---|
| H3 | `data/processed/prompt_examples/prompt_examples.parquet` | `479df22e16bf6db46aadd5528ae2045f784b038fe8b3c45b98b6dbb94627513f` | `133078` |
| H4 | `data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet` | `f0fe167a2b9d89c47bf9b0f46d74238a2c49f15cdd06c4b2cef812766874dac6` | `133559` chunks |
| H5 matrix | `data/processed/prompt_examples_h5/h5-e5-small-v2-v1/embeddings.npy` | `8ba645c4a55ca6ef2e1e95c44ab28e684ec3854dddbe593186d78d7e3e6c3875` | `[133559, 384]`, `float32` |
| H5 mapping | `data/processed/prompt_examples_h5/h5-e5-small-v2-v1/chunk_embedding_map.parquet` | `c19b41b7f0d42ee05246c4d70153ace6ecff6f3fc3d351f038d58a0ed65a88f1` | `133559` |

Source counts: H3 `{"JailbreakBench/JBB-Behaviors": 300, "allenai/wildjailbreak": 132778}`; H4/H5 `{"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249}`.

## Verification checks

| Check | Result | Detail |
|---|---|---|
| artifact_existence | **PASS** | H3 canonical=True; H4 chunks=True; H5 matrix=True; H5 mapping=True |
| recorded_hashes | **PASS** | all artifact hashes match their authoritative manifests |
| expected_row_counts | **PASS** | H3=133078, H4=133559, H5_mapping=133559, H5_matrix_rows=133559 |
| source_counts | **PASS** | H3={'JailbreakBench/JBB-Behaviors': 300, 'allenai/wildjailbreak': 132778}; H4={'JailbreakBench/JBB-Behaviors': 310, 'allenai/wildjailbreak': 133249}; H5={'JailbreakBench/JBB-Behaviors': 310, 'allenai/wildjailbreak': 133249} |
| embedding_dimensions_dtype | **PASS** | shape=[133559, 384], dtype=float32 |
| h4_h3_lineage | **PASS** | H4 canonical IDs=133078, H3 IDs=133078 |
| h4_source_lineage | **PASS** | H4 retains H3 source identity fields |
| h4_h5_mapping | **PASS** | H5 mapping covers H4 chunks exactly once in explicit row order |
| h5_source_identity | **PASS** | H5 mapping preserves source/document identity |
| step_i_lexical_availability | **PASS** | H3 canonical text is available and current I1/I2 configuration references derived H4/H5 artifacts |
| step_q_availability | **PASS** | H3 records and H4 chunks retain the fields needed for later Q matching/provenance |
| step_g_centroid_isolation | **PASS_WITH_WARNING** | Step-G files=0; H5 references=0 |
| step_n_o_stage2_isolation | **PASS_WITH_WARNING** | Step-N/O files=0; H5 references=0 |
| step_s_logistic_isolation | **PASS_WITH_WARNING** | Step-S files=0; H5 references=0 |

## Downstream interpretation

H3 canonical prompt text and H4 chunks are present with source identity for later
Step I lexical analysis and Step Q matching/template analysis. The current Step I
configuration consumes H4/H5-derived inputs; this audit does not decide or change
revised lexical contrasts or Q methodology. No implemented Step G centroid stage,
Step N/O Stage-2 feature stage, or Step S logistic stage was found in the current
repository, so their isolation is verified as “no observed usage” rather than a
claim about future code. This is why the overall status is warning-level when
those stages are absent.

## Conclusion

H1–H5 integration checks are **PASS_WITH_WARNING**. No discrepancy was repaired or
silently ignored. The linked I3 review CSV was not used because H6 is limited to
artifact/provenance compatibility.
