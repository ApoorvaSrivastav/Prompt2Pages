# Step F5.3b — Improved E5 Probe and TF-IDF Control

Generated: 2026-12-29T06:57:41.932005+00:00

## Scope

This is a baseline-control experiment on the original F3 E5 embeddings and authoritative C5 text. It does not modify F2/F3/F4/F5.3 artifacts and does not implement LEACE, INLP, projections, centroids, filtering scores, or F5.4.

## Input audit

All requested F3 hashes matched: embeddings `0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d`, index `c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229`, manifest `ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00`. The authoritative C5/F2 text was joined by immutable `chunk_id` and matched every F3 `chunk_text_sha256`.
Population: 377 chunks; `teaches=88`, `discusses=289`; positive-class prevalence / random AUPRC baseline: `0.233422`.

## Fold and nested-CV design

The exact existing F5.3 `fold_assignments.parquet` artifact was reused; no folds were regenerated. Five outer folds keep every parent document in exactly one fold. Within each outer training set, four parent-document-grouped inner folds select C by mean AUPRC. Outer held-out labels are never used for C selection.

## Required comparison

| Representation | Train AUROC | Held-out AUROC | Train AUPRC | Held-out AUPRC |
|---|---:|---:|---:|---:|
| E5 | 0.9633 | 0.8334 | 0.9002 | 0.6071 |
| TF-IDF | 1.0000 | 0.8172 | 1.0000 | 0.6224 |

## Direct answers

- **Does improved E5 probing recover label separation?** Yes. Held-out E5 AUROC/AUPRC are `0.8334/0.6071`, above the random AUPRC baseline `0.2334`.
- **Does TF-IDF recover label separation?** Yes. Held-out TF-IDF AUROC/AUPRC are `0.8172/0.6224`, also above the random baseline.
- **Generalization gap:** E5 train-to-held-out AUROC/AUPRC gaps are `0.1299/0.2930`; TF-IDF gaps are `0.1828/0.3776`. TF-IDF fits the training folds perfectly, so its larger gap is a material warning.
- **Which representation performs better?** TF-IDF has slightly higher held-out AUPRC and macro-F1; E5 has slightly higher held-out AUROC and balanced accuracy. Neither dominates on every metric.
- **Are results consistent across folds?** Both remain above the random AUPRC baseline in every outer fold, but TF-IDF varies more, especially in fold 2. E5 is comparatively steadier.
- **Is LEACE scientifically justified next?** Yes, as a controlled hypothesis-testing experiment because improved E5 probing demonstrates linear label information. It is not yet justified as a corrective method: LEACE must reuse these grouped folds and be compared against both controls.

## Held-out metrics

| Representation | Macro-F1 | Balanced accuracy | Teaches precision | Teaches recall |
|---|---:|---:|---:|---:|
| E5 | 0.7025 ± 0.0358 | 0.7229 ± 0.0519 | 0.5138 ± 0.0519 | 0.6353 ± 0.1399 |
| TF-IDF | 0.7131 ± 0.0835 | 0.6997 ± 0.0821 | 0.6416 ± 0.1211 | 0.4791 ± 0.1669 |

## Selected hyperparameters

| Representation | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| E5 | 0.01 | 0.001 | 0.001 | 0.01 | 0.001 |
| TF-IDF | 1 | 10 | 100 | 100 | 10 |

## Per-source label performance

| Representation | Split | Source | Chunks | Parent documents | AUROC | AUPRC | Macro-F1 | Balanced accuracy |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E5 | heldout | GitHub | 57 | 26 | 0.8735 | 0.7716 | 0.7689 | 0.7993 |
| E5 | heldout | LessWrong | 55 | 32 | 0.6968 | 0.2614 | 0.5612 | 0.5612 |
| E5 | heldout | arXiv | 265 | 32 | 0.8014 | 0.5744 | 0.7018 | 0.7209 |
| E5 | train | GitHub | 228 | 26 | 0.9860 | 0.9799 | 0.8869 | 0.9154 |
| E5 | train | LessWrong | 220 | 32 | 0.9568 | 0.7661 | 0.8409 | 0.8949 |
| E5 | train | arXiv | 1060 | 32 | 0.9667 | 0.9093 | 0.8594 | 0.8956 |
| TF-IDF | heldout | GitHub | 57 | 26 | 0.8324 | 0.8331 | 0.8643 | 0.8404 |
| TF-IDF | heldout | LessWrong | 55 | 32 | 0.4973 | 0.2036 | 0.5455 | 0.5412 |
| TF-IDF | heldout | arXiv | 265 | 32 | 0.7625 | 0.4880 | 0.6943 | 0.6807 |
| TF-IDF | train | GitHub | 228 | 26 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TF-IDF | train | LessWrong | 220 | 32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TF-IDF | train | arXiv | 1060 | 32 | 1.0000 | 1.0000 | 0.9948 | 0.9975 |

## Interpretation

The original F5.3 label probe was at majority-baseline behavior. This F5.3b experiment shows that scaling, class weighting, and nested C selection recover linear label separation in E5 space, while TF-IDF provides a strong lexical control. Weak linear-probe performance would not prove the absence of nonlinear information, but the improved probe now supplies evidence of linear information in this grouped sample.

The conclusion is limited to this sample and grouped design.

## Limitations

Parent documents, rather than chunks, are the independent grouping unit. LessWrong and other source-specific estimates may have limited parent-document support. Training metrics are optimistic in-sample diagnostics; held-out metrics are the relevant generalization control. The 377-row seed population is not a corpus-prevalence estimate.

## Reproducibility

Python `3.11.18`; NumPy `2.4.6`; pandas `3.1.2`; scikit-learn `1.9.1`.
E5 preprocessing: training-only `StandardScaler`; TF-IDF: training-only lowercase English token pattern `(?u)\b\w\w+\b`, unigrams/bigrams, Unicode accent stripping, L2 normalization. Both use balanced L2 logistic regression and C sweep `[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`.

## Final audit

PASS WITH WARNING — all 377 chunks were included, exact F5.3 folds were reused, parent-document leakage was prevented, and nested preprocessing/tuning was isolated to training data. Review the report before LEACE is considered.

