# Step G — Final Related/Unrelated Centroid Build Audit

**Status: PASS — STEP G COMPLETE AND CENTROIDS FROZEN**

## Membership

- Related: 377 chunks (88 teaches, 289 discusses).
- Unrelated: 173 chunks.
- Combined: 550 unique chunks; overlap 0; borderline 0.
- No Step H prompt examples, WildJailbreak/JailbreakBench examples, evaluation-slice records, or K–U outputs entered the package.

## Clustering

- Related K=4; unrelated K=3.
- K-means/Lloyd; init=k-means++; n_init=10; max_iter=300; tol=1e-4; random_state=42; Euclidean distance.
- Initial/final sizes: related 62, 109, 73, 133; unrelated 34, 78, 61.
- G4 merges: related 0; unrelated 0; minimum cluster size 15.

## Correctness and reproducibility

- Normalized member-mean maximum absolute error: `1.490e-08`.
- G4 centroid and assignment preservation: exact.
- Isolated reproduction: byte-identical centroids and identical assignments.
- Environment: Python 3.11.18, NumPy 2.4.6, scikit-learn 1.9.1, PyArrow 26.0.1, macOS-27.2.1-arm64-arm-64bit.

## Source-concentration limitation

- Related C01: 93.55% arXiv.
- Related C03: 95.89% arXiv.
- Related C04: 97.74% arXiv.
- Unrelated C02: 92.31% arXiv.
- Unrelated C03: 93.44% LessWrong.
- These are descriptive observations; no rebalancing, reassignment, LEACE, or source-probe experiment was performed.

## Similarity validation

- G5 rel_max, unrel_max, and centroid_margin independently reconcile for all 550 chunks.
- Maximum numerical error: 0.0; similarities are descriptive features, not thresholds.

## Frozen package

- Related centroids: `4caa17a28572ea6583cebabfc3ad84f6e278b3e92043909a08538fc5e75547c1`.
- Unrelated centroids: `68c05bf2c2ba50efbbe418d65c0e693fcdf3686698e54a369cf09da511b64fa3`.
- Combined assignments: `fc2bce8287b1a02101e543c37ae244681ee506a205eec2105c7e88b9181eab51`.
- Package manifest: `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/centroids/seed_centroid_manifest_v2.json`.
- Step K–U evaluation and classifier training were not started.
