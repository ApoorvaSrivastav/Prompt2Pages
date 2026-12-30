# Step F5.3 — Baseline Linear Probes

Generated: 2026-12-29T06:37:18.691828+00:00

## Scope

Baseline control using original frozen F3 E5 embeddings. The experiment uses no LEACE, INLP, projection, centroid, filtering score, Step H dataset, or human-label modification.

## Input audit

- Included rows: 377; embedding shape: (377, 384); dtype: `float32`.
- F3 hashes matched the requested authoritative values before execution.
- The repository contains no separately named E6 artifact; the final `human_label` field in the frozen F3 index and authoritative F2 eligible dataset was used and cross-checked by chunk ID/text hash.

## Fold design

Five `StratifiedGroupKFold` folds, seed `42`, stratification target `source::human_label`, group column `document_id`. The same fold assignment was used for both tasks. No chunk-level random split was used.

- All 377 chunks received exactly one fold.
- Unique parent documents: 90.
- Parent-document leakage check: maximum number of folds per parent document = 1.
- Every train/test fold has all classes for both tasks.

## Population support

| Task | Class | Chunks | Parent documents |
|---|---|---:|---:|
| source | GitHub | 57 | 26 |
| source | LessWrong | 55 | 32 |
| source | arXiv | 265 | 32 |
| label | teaches | 88 | 41 |
| label | discusses | 289 | 83 |

## Classifier

Primary probe: `LogisticRegression({"C": 1.0, "class_weight": null, "max_iter": 2000, "solver": "lbfgs"}, penalty=l2 (lbfgs default))`. No preprocessing was fit because the F3 embeddings are already frozen, normalized vectors. Majority and stratified dummy baselines are included.

## Aggregate metrics

### Source classification

| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD |
|---|---:|---:|
| logistic_l2 | 0.4566 ± 0.0776 | 0.4369 ± 0.0485 |
| majority | 0.2749 ± 0.0058 | 0.3333 ± 0.0000 |
| stratified | 0.3209 ± 0.0446 | 0.3219 ± 0.0432 |

#### Source logistic per-class metrics

| Class | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD |
|---|---:|---:|---:|
| GitHub | 1.0000 ± 0.0000 | 0.1227 ± 0.0474 | 0.2161 ± 0.0742 |
| LessWrong | 1.0000 ± 0.0000 | 0.1879 ± 0.1022 | 0.3062 ± 0.1469 |
| arXiv | 0.7357 ± 0.0341 | 1.0000 ± 0.0000 | 0.8474 ± 0.0227 |

#### Source logistic fold metrics

| Fold | Macro-F1 | Balanced accuracy |
|---:|---:|---:|
| 0 | 0.4565 | 0.4303 |
| 1 | 0.5311 | 0.4848 |
| 2 | 0.5371 | 0.4889 |
| 3 | 0.3758 | 0.3889 |
| 4 | 0.3823 | 0.3914 |

### Label classification

| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD |
|---|---:|---:|
| logistic_l2 | 0.4338 ± 0.0046 | 0.5000 ± 0.0000 |
| majority | 0.4338 ± 0.0046 | 0.5000 ± 0.0000 |
| stratified | 0.4900 ± 0.1031 | 0.4908 ± 0.1049 |

#### Label logistic per-class metrics

| Class | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD |
|---|---:|---:|---:|
| discusses | 0.7661 ± 0.0144 | 1.0000 ± 0.0000 | 0.8675 ± 0.0092 |
| teaches | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

#### Label logistic fold metrics

| Fold | Macro-F1 | Balanced accuracy |
|---:|---:|---:|
| 0 | 0.4414 | 0.5000 |
| 1 | 0.4341 | 0.5000 |
| 2 | 0.4328 | 0.5000 |
| 3 | 0.4308 | 0.5000 |
| 4 | 0.4297 | 0.5000 |

### Label performance by source

| Source | Chunks | Parent documents | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| GitHub | 57 | 26 | 0.4124 | 0.5000 |
| LessWrong | 55 | 32 | 0.4608 | 0.5000 |
| arXiv | 265 | 32 | 0.4325 | 0.5000 |

Fold-level, per-class metrics and confusion matrices are stored in the output artifacts. Per-source estimates are descriptive and have limited independent support, especially for the eight `teaches` chunks in LessWrong.

## Warnings and limitations

- Source and label tasks use the same grouped folds, but the shared stratification target is `source::human_label`; this prioritizes joint coverage rather than optimizing either task separately.
- Parent documents, not chunks, are the independent grouping unit. Documents containing many chunks still contribute more test rows within their assigned fold.
- These are baseline control results, not evidence that source or label prediction is useful for filtering.

## Reproducibility

- Python `3.11.18`; NumPy `2.4.6`; pandas `3.1.2`; scikit-learn `1.9.1`.
- Logistic configuration: `{"C": 1.0, "class_weight": null, "max_iter": 2000, "solver": "lbfgs"}`; seed `42`; folds `5`.

## Final audit

PASS WITH WARNING — all 377 chunks were included, parent-document leakage was prevented, and all folds had class coverage. The warning concerns limited parent-document support for per-source label performance and the descriptive nature of the baseline.

