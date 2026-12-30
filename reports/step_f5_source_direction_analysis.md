# Step F5.1–F5.2 — Source-Specific Label Direction and Stability Analysis

Generated: 2026-12-29T05:50:28.405824+00:00

## Scope

Diagnostic-only analysis of frozen F3 embeddings. No scoring function, source projection, centroid-based filter, threshold, LEACE, INLP, Step G artifact, or Step H dataset was used.

## Input validation

- F3 rows/dimensions: (377, 384); dtype: `float32`.
- F3 embeddings SHA-256: `0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d`; F3 index SHA-256: `c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229`; F3 manifest SHA-256: `ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00`; F2 SHA-256: `72c7348f4174cb87215944fa7383f0f41f2bed195fcfc02d9c0f472b10181cd2`.
- All chunk IDs are unique and map one-to-one to vector rows; all sources, labels, document IDs, and text hashes are present.

## Sample support

| Source | Teaches chunks | Discusses chunks | Teaches documents | Discusses documents | Documents with both labels |
|---|---:|---:|---:|---:|---:|
| GitHub | 17 | 40 | 10 | 22 | 6 |
| LessWrong | 8 | 47 | 7 | 29 | 4 |
| arXiv | 63 | 202 | 24 | 32 | 24 |

Overall unique parent documents: 90; documents contributing to both labels: 34.
Document-level counts, not chunk counts, are the effective independent support for the bootstrap.

## Centroid and direction method

For each source and label, chunk embeddings were first averaged within each parent document. The source/label centroid is the mean of those document representations. The direction is `normalize(teaches_centroid - discusses_centroid)`. Centroids and directions are stored separately.

| Source | Teaches documents | Discusses documents | Raw direction magnitude |
|---|---:|---:|---:|
| GitHub | 10 | 22 | 0.14254095 |
| LessWrong | 7 | 29 | 0.14696684 |
| arXiv | 24 | 32 | 0.10008667 |

## Pairwise directional consistency

| Source pair | Cosine similarity | Angle (degrees) |
|---|---:|---:|
| GitHub / LessWrong | -0.01291766 | 90.7401 |
| GitHub / arXiv | 0.21359900 | 77.6667 |
| LessWrong / arXiv | 0.15409938 | 81.1354 |

Interpretation uses the observed values only: positive cosine indicates broad alignment, values near zero indicate orthogonality, and negative values indicate opposing directions. No pass/fail threshold was imposed.

## Parent-document bootstrap

2000 replicates; seed `42`; documents resampled with replacement within source; every chunk belonging to a sampled document was retained, including documents containing both labels. Invalid replicates were recorded rather than repaired.

| Source | Invalid | Direction magnitude median [2.5%, 97.5%] | Stability to full direction median [2.5%, 97.5%] |
|---|---:|---|---|
| GitHub | 0 | 0.17826492 [0.14318554, 0.23017837] | 0.80733365 [0.61070557, 0.90058675] |
| LessWrong | 0 | 0.19089720 [0.15714141, 0.26816436] | 0.76997587 [0.56713361, 0.88689879] |
| arXiv | 0 | 0.11478886 [0.09709622, 0.13784670] | 0.87091717 [0.77192332, 0.92784795] |

| Source pair | Valid | Median bootstrap cosine [2.5%, 97.5%] | Positive fraction | Negative fraction |
|---|---:|---|---:|---:|
| GitHub / LessWrong | 2000 | -0.00706461 [-0.15833728, 0.13072927] | 0.464500 | 0.535500 |
| GitHub / arXiv | 2000 | 0.14782150 [-0.00191854, 0.29855097] | 0.973500 | 0.026500 |
| LessWrong / arXiv | 2000 | 0.10285343 [-0.00884278, 0.19793855] | 0.962500 | 0.037500 |

## Interpretation

The direction estimates should be interpreted jointly with parent-document support and bootstrap intervals. LessWrong has only eight teaches chunks and its document-level support is therefore especially limited. A wide interval or low stability for LessWrong is evidence of uncertainty from small independent support, not by itself evidence of a genuine source-label interaction.

No automatic source-subspace removal or correction is recommended by this diagnostic. The result is intended to determine whether later F5 analysis needs additional investigation.

## Reproducibility

Python `3.11.18`; NumPy `2.4.6`; pandas `3.1.2`.

## Final interpretation

INCONCLUSIVE — source-direction stability must be judged with the parent-document support and bootstrap intervals above; this report does not authorize later scoring or filtering.

