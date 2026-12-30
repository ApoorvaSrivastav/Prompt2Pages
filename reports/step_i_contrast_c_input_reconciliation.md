# Step I2.1 — Contrast C Input Reconciliation

**Status: PASS_WITH_DOCUMENTED_LIMITATION**

## Class reconciliation

| Class | Chunks | Distinct parent documents |
|---|---:|---:|
| Related (`teaches + discusses`) | 377 | 90 |
| Unrelated | 173 | 80 |

| Validation | Result |
|---|---:|
| Historical related I1/Step E-to-C5 text mismatch | 1 |
| Canonical related C5 text/parent/hash mismatches after rebuild | 0/0/0 |
| Unrelated authoritative label/text/parent/hash mismatches | 0/0/0/0 |
| Duplicate related chunk IDs | 0 |
| Duplicate unrelated chunk IDs | 0 |
| Original A/B artifacts unchanged | True |

## Parent-document dependence

The one historical related text mismatch is the documented frozen discrepancy
for chunk `7f67f5a9218874cee8145423fadecd236fbab54c2d366abac75b85cae3aaeb00`:
the original I1/Step E text lacks U+0010/U+0011 present in canonical C5. The
Contrast C input was rebuilt from canonical C5 text, and the resulting text,
parent ID, and hash checks are all zero-mismatch.

Support is reported at both levels. Raw occurrence counts count lexical token
occurrences across chunks. Chunk support counts distinct chunk IDs. Parent-
document support counts distinct `source_document_id` values. Repeated chunks
from one parent therefore can increase raw occurrences and chunk support, while
parent-document support caps that parent at one. Unrelated has 173 chunks from
80 parents, so the negative class is clustered and the score is not an estimate
from 173 independent documents. Related parent support is likewise reported
explicitly and should be used when interpreting the small labelled sample.

Unrelated chunks per parent distribution (number of parents by chunk count):
`{"1": 31, "2": 24, "3": 14, "4": 5, "5": 4, "6": 2}`

Related chunks per parent distribution (number of parents by chunk count):
`{"1": 26, "10": 6, "11": 4, "12": 1, "13": 2, "2": 17, "3": 12, "4": 5, "5": 4, "6": 3, "7": 3, "8": 3, "9": 4}`

## Provenance

```json
{
  "class_counts": {
    "related_chunks": 377,
    "related_parent_documents": 90,
    "unrelated_chunks": 173,
    "unrelated_parent_documents": 80
  },
  "historical_status_manifest": {
    "bytes": 22167,
    "path": "data/manifests/step_i_artifact_status_manifest.json",
    "sha256": "018ae76d0b307fd9da9aae5513139df15eb087e9697c0e49981e43cd3824d99c"
  },
  "i1_1_manifest": {
    "bytes": 16003,
    "path": "data/lexicon/i1_1_unrelated_r1_20261229/manifest.json",
    "sha256": "b17f72fc7d47758b14b94479922b9c8c48827a113019d0e50017794752cf2247"
  },
  "i1_1_unrelated_records": {
    "bytes": 1231111,
    "path": "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_processed_records.parquet",
    "sha256": "f1d9a4d31cbbcbc89db3dae635957e9dd7a8d8bccc9e583e283fff91444cc37d"
  },
  "i1_1_unrelated_term_counts": {
    "bytes": 3473136,
    "path": "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_term_counts.parquet",
    "sha256": "981130ddf38abf8a7beae49e52b697521c895f2d10eb8cff50eb4d6b16252d43"
  },
  "i1_input_manifest": {
    "bytes": 2895,
    "path": "data/lexicon/i1_input_manifest.json",
    "sha256": "af68dc30a882fa61ad9bb59300fef9e6d557b59dba37fdbd3c64ee9842029382"
  },
  "i1_processing_config": {
    "bytes": 2000,
    "path": "data/lexicon/i1_processing_config.json",
    "sha256": "221a232ab01580e7444088f9fc10e51d715ba398b97ef55c3db1855b5a90e13f"
  },
  "original_i1_records": {
    "bytes": 424145047,
    "path": "data/lexicon/i1_processed_records.parquet",
    "sha256": "bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283"
  },
  "original_i2_candidates": {
    "bytes": 370961622,
    "path": "data/lexicon/lexicon_candidates.parquet",
    "sha256": "0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c"
  },
  "step_c_chunks": {
    "bytes": 5746360,
    "path": "data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet",
    "sha256": "44d3c16eefb8d2b02ec9af2ef9900a18c5b7c5b61f1d2233c24476e5aa8e5049"
  },
  "step_e_final_master_labels": {
    "bytes": 2884813,
    "path": "data/processed/seed_step_e/step_e_final_master_labels_550.csv",
    "sha256": "ab91fb40b91e721a23f08312d0a70814cb99518427a3107762ab1a8be0f1ab3a"
  },
  "step_i_specification": {
    "bytes": 22339,
    "path": "docs/From_Prompts_to_Pages_Step_I_Lexicon_Construction.md",
    "sha256": "932a6c880ee7281c6b2fd26a012d0d78760800675df8ebc4711b3643fc1fb8d5"
  }
}
```
