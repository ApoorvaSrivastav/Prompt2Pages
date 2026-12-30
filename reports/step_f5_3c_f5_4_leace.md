# Step F5.3c/F5.4 — Per-Source Baseline Audit and Actual-Source LEACE

Generated: 2026-12-29T08:22:21.096564+00:00

## Scope

Diagnostic experiment only. No filtering score, centroid, INLP, partial/task-aware projection, Step H data, or mitigation was implemented. Frozen F2/F3/F4/F5.3/F5.3b artifacts were not modified.

## Input and fold audit

F3 embeddings/index/manifest hashes matched `0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d`, `c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229`, `ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00`. Rows: 377; shape: (377, 384); dtype: `float32`. Exact F5.3 five-fold artifact was reused; maximum folds per parent document: 1.

| Source | Teaches chunks | Discusses chunks | Teaches parent docs | Discusses parent docs |
|---|---:|---:|---:|---:|
| GitHub | 17 | 40 | 10 | 22 |
| LessWrong | 8 | 47 | 7 | 29 |
| arXiv | 63 | 202 | 24 | 32 |

## LEACE implementation

Project closed-form LEACE `1.0.0`; no external LEACE package was available. For centered X and centered one-hot C: `W = Sigma_CX Sigma_XX^+`; `T = I - Sigma_XX W^T (W Sigma_XX W^T)^+ W`; transformed data are `(X - mean) T^T + mean`. Covariances use population normalization (`ddof=0`), Moore–Penrose pseudoinverse `rcond=1e-10`, and the global mean is preserved. The fitted transformation and source labels are training-only. Effective rank is the numerical rank of `W Sigma_XX W^T`; residual source-predictor covariance is recorded per fold.

## F5.3c baseline per-source held-out label metrics

The original F5.3b out-of-fold predictions were reused. Parent-document bootstrap intervals are in `f5_3c_baseline_source_bootstrap.parquet` and are percentile 95% intervals over parent documents.

| Representation | Source | AUROC | AUPRC |
|---|---|---:|---:|
| E5 | GitHub | 0.8735 | 0.7716 |
| E5 | LessWrong | 0.6968 | 0.2614 |
| E5 | arXiv | 0.8014 | 0.5744 |
| TF-IDF | GitHub | 0.8324 | 0.8331 |
| TF-IDF | LessWrong | 0.4973 | 0.2036 |
| TF-IDF | arXiv | 0.7625 | 0.4880 |

## LEACE held-out summaries

| Condition | Task | AUROC | AUPRC | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|
| Actual-source LEACE | source | 0.5000 | 0.3333 | 0.0876 | 0.3333 |
| Actual-source LEACE | label | 0.8366 | 0.6242 | 0.7139 | 0.7412 |
| Shuffled-source LEACE (20 seeds) | label | 0.8228 ± 0.0095 | 0.6020 ± 0.0201 | — | — |

## Transformation and numerical diagnostics

| Condition | Effective rank | Removed dimensions | Max residual source covariance | Condition number |
|---|---:|---:|---:|---:|
| Actual-source LEACE | 2.00 ± 0.00 | 2.00 ± 0.00 | 1.032e-16 | 2.131e+00 |
| Shuffled-source LEACE | 2.00 ± 0.00 | 2.00 ± 0.00 | 5.655e-17 | 2.131e+00 |

## Actual-source LEACE per-source label AUROC/AUPRC

| Source | AUROC | AUPRC |
|---|---:|---:|
| GitHub | 0.8456 | 0.8197 |
| LessWrong | 0.6223 | 0.2441 |
| arXiv | 0.8166 | 0.5900 |

## Required comparison

| Representation / condition | Source prediction | Overall label AUROC | Overall label AUPRC | GitHub AUROC | LessWrong AUROC | arXiv AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Original E5 | macro-F1 0.4566 | 0.8334 | 0.6071 | 0.8735 | 0.6968 | 0.8014 |
| Original TF-IDF reference | not fitted | 0.8172 | 0.6224 | 0.8324 | 0.4973 | 0.7625 |
| Actual-source LEACE | macro-F1 0.0876 | 0.8366 | 0.6242 | 0.8456 | 0.6223 | 0.8166 |
| Shuffled-source LEACE (20 seeds) | not measured | 0.8228 | 0.6020 | not measured | not measured | not measured |

## Parent-document bootstrap intervals

| Condition | Source | AUROC 2.5–97.5% | AUPRC 2.5–97.5% |
|---|---|---:|---:|
| Original E5 | GitHub | 0.6941–0.9431 | 0.5044–0.9296 |
| Original E5 | LessWrong | 0.4665–0.7388 | 0.0963–0.4178 |
| Original E5 | arXiv | 0.7108–0.8370 | 0.3903–0.6489 |
| Actual-source LEACE | GitHub | 0.6404–0.9643 | 0.5629–0.9417 |
| Actual-source LEACE | LessWrong | 0.4042–0.8403 | 0.1034–0.4258 |
| Actual-source LEACE | arXiv | 0.7458–0.8737 | 0.4793–0.6898 |

## Interpretation and final answers

- **Source prediction before/after LEACE:** the original F5.3 source prediction is preserved in the F5.3b/F5.3 artifacts; actual-source LEACE source-task metrics above measure the residual predictability. Exact zero residual covariance does not guarantee zero nonlinear or finite-sample classifier predictability.
- **Overall label change:** compare actual-source LEACE to original E5 in the table above and F5.3b report; this is a grouped sample estimate, not a population claim.
- **Within-source performance:** per-source values are reported, but LessWrong has limited independent teaches support and must not support a strong conclusion.
- **LessWrong support:** insufficient for reliable subgroup AUROC interpretation when teaches parent-document support is below 15; the support table is authoritative.
- **Actual versus shuffled LEACE:** shuffled-source results are a 20-seed projection control. Similar changes suggest projection effects; materially different changes are evidence consistent with source-specific removal, not proof of causal entanglement.
- **Entanglement conclusion:** a label decrease alone is not proof of harmful source interference. Evidence requires source predictability reduction plus comparison to shuffled controls and subgroup stability.
- **Next action:** stop here unless the measured comparison motivates a separately approved experiment; do not automatically implement a mitigation.

## Reproducibility

Python `3.11.18`; NumPy `2.4.6`; pandas `3.1.2`; scikit-learn `1.9.1`. Config and input hashes are recorded in the run manifest. Shuffle seeds: `[101, 202, 303, 404, 505, 606, 707, 808, 909, 1001, 1102, 1203, 1304, 1405, 1506, 1607, 1708, 1809, 1910, 2011]`.

## Final audit

PASS WITH WARNING — frozen inputs and exact folds were reused, nested LEACE fitting was isolated to inner/outer training data, 20 shuffled controls were run, and LessWrong support is explicitly limited. Review the generated metrics before drawing an entanglement conclusion.
