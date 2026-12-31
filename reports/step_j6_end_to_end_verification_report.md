# Step J6 verification

## A. Executive summary

Final status: **PASS_WITH_LIMITATIONS**. J1–J5 contract compatibility, deterministic synthetic end-to-end integration, failure propagation, provenance hashing, and reproducibility were verified. Real population-level J1/J2/J3 artifacts were not available, so population readiness is not established.

## B. J0–J5 inventory

| Step | Path | Purpose | Mutability | Exists | SHA-256 |
|---|---|---|---|---:|---|
| J1 | `src/prompt2pages/data/step_j1_lexical_filter.py` | implementation | mutable | True | `94fa146deb0487bb7944f52859eb5801510b73e2e8fb5737eb99419552ab4b6e` |
| J1 | `docs/step_j1_lexical_filter_contract.md` | contract | frozen | True | `456a73eed50fe28d917a2755dae02f5cdc00e5890f4ac034635a65244308464d` |
| J1 | `tests/test_step_j1_lexical_filter.py` | tests | mutable | True | `6fcd65b876b10a2dda87ce99e4cf7897e7f8ab6666f21276a49f126a5ecb72c1` |
| J1 | `data/lexicon/step_i4_5_lexicon_v1_20261230/lexicon_v1.parquet` | frozen lexicon | frozen | True | `f4db9e7f4daaadb84dc11bd8544f9f7c45c39424e875314ec02b6d1a0895d294` |
| J2 | `src/prompt2pages/data/step_j2_embeddings.py` | implementation | mutable | True | `c1b3ef0e8c02428179fc45790428610e9178522b17860bf741cff101509eeba8` |
| J2 | `docs/step_j2_embeddings_contract.md` | contract | frozen | True | `336ed20e95d84a57dbd477309e038b4354a867b5f896fd6d2309b1a88dd45ade` |
| J2 | `tests/test_step_j2_embeddings.py` | tests | mutable | True | `945b29133eb461b0c524e24f15182269eb660f15c85047c54ae853b2065a0242` |
| J2 | `data/centroids/seed_centroid_manifest_v2.json` | G7 centroid manifest | frozen | True | `280af84c3f55cb49e2c51952d370249c8901f43e6655c1f3f26afb0ba27d34e6` |
| J3 | `src/prompt2pages/data/step_j3_classifier_inference.py` | implementation | mutable | True | `1ec78cc996336ee41d5a5702f2e589dc08b7cf88a3b7bc792d41948b166524cf` |
| J3 | `docs/step_j3_classifier_inference_spec.md` | contract | frozen | True | `8da32c0cc0dea7fccb79981fb69525fc61e41dd3f4181fdd1a84ed645b2aa6fc` |
| J3 | `docs/step_j3_output_schema_proposal.md` | schema | frozen | True | `d64b465d59938bfcd03f3a8d2548dafcff353c2e2bf111bacd652d675d3da471` |
| J3 | `configs/step_j3_classifier_inference.yaml` | configuration | frozen | True | `845b149a060d6c05bee4043fc6dfd9eb0f607fc7103b820c3d745149ded257f5` |
| J3 | `tests/test_step_j3_classifier_inference.py` | tests | mutable | True | `af2f6e4080b3535038f663659e7b91b0d6c43372b0bc6fc90250992a044a8841` |
| J3 | `tests/test_step_j3_4c_prompt_guard_mapping.py` | mapping tests | mutable | True | `b1a5aa8019be8caf8a806ced11130e42032e40839c4f1eeab6624c451bc296f6` |
| J3 | `data/analysis/step_j3_4c_prompt_guard_mapping/frozen_fixture_v1.json` | mapping fixture | frozen | True | `2fb1c38d056c89b5577ee81145da2a0dc2f97714dd5175beb1920e9db4794c0f` |
| J3 | `data/analysis/step_j3_4c_prompt_guard_mapping/results_v1.json` | mapping results | frozen | True | `fb6735edc38be1e0c02ef3017dc3f2f5f40b92a73534797d3639100756a584f7` |
| J4 | `src/prompt2pages/data/step_j4_aggregation.py` | implementation | mutable | True | `4399ae6c65f5b3b5422f9d6116d095192db395d428c656ed2d1540023bbbaa5b` |
| J4 | `docs/step_j4_document_aggregation_contract.md` | contract | frozen | True | `dd6b0d589ef5468f6796a0dbad36de9c0681b0d45e3964e249cbf5a43aed1774` |
| J4 | `docs/step_j4_output_schema.md` | schema | frozen | True | `a92ebd22424327c66b0789cceff70b590a688780db1da1ae3744be06f7432222` |
| J4 | `tests/test_step_j4_aggregation.py` | tests | mutable | True | `ab196db5402693887d147dafd251e6c886bc317aea2ffa0b61c515fd94d717bd` |
| J4 | `data/manifests/step_j4_manifest_v1.json` | freeze manifest | frozen | True | `d9f3f10d7718ff72b9198afa74a05d07fd2971e8501f0f7f83a6cb138467bd4e` |
| J5 | `src/prompt2pages/data/step_j5_quantile_bands.py` | implementation | mutable | True | `782145fd18bd1cd00c7915070f51101c866948f275c4ceafe817b3dd9a50510f` |
| J5 | `docs/step_j5_centroid_margin_quantile_bands_contract.md` | contract | frozen | True | `8279b99429c6b3ff9fe6c0c97b8a3777dc4a33aed4dd94d466eea68c97c67dbd` |
| J5 | `docs/step_j5_output_schema.md` | schema | frozen | True | `e02110f7d4cf2a332bfd6866eb7475d7fa189eba5a2cb55667f1dc4e949be7f1` |
| J5 | `tests/test_step_j5_quantile_bands.py` | tests | mutable | True | `64fc5d9c14f321aa0b9050bafbfb479ca3313b522c343a9a9244c53b25350092` |
| J5 | `data/manifests/step_j5_manifest_v1.json` | freeze manifest | frozen | True | `2aaa768aa952cb5149deaddcca399b65e660a90a34c71e3c18ddb221eaf70ffc` |

J0 has no separate implementation artifact in the repository; J0 environment history is represented by the environment provenance in the freeze manifest.

## C. Contract compatibility

See `step_j6_contract_compatibility_audit.md`; no synthetic contract discrepancy was found.

## D. Synthetic integration

See `step_j6_synthetic_integration_report.md`. The real J1–J5 interfaces processed 32 synthetic documents, including lexical rejection, lexical failure, embedding failure, classifier partial coverage, and multi-signal aggregation.

## E. Reproducibility

Exact equality held across two identical runs for chunk lineage, J4 features, J5 boundaries, assignments, manifests, and J2 embedding bytes. See `step_j6_reproducibility_report.md`.

## F. Missingness and failure audit

See `step_j6_missingness_audit.md`; no tested failure was converted into zero, unrelatedness, or a fabricated low maliciousness score.

## G. Regression and Ruff

* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j1_lexical_filter.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j2_embeddings.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j3_classifier_inference.py tests/test_step_j3_4c_prompt_guard_mapping.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j4_aggregation.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j5_quantile_bands.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q tests/test_step_j6_verification.py` — **PASS** (return code 0).
* `PYTHONPATH=.:src ./.venv/bin/pytest -q` — **PASS** (return code 0).
* `./.venv/bin/ruff check src/prompt2pages/data/step_j1_lexical_filter.py src/prompt2pages/data/step_j2_embeddings.py src/prompt2pages/data/step_j3_classifier_inference.py src/prompt2pages/data/step_j4_aggregation.py src/prompt2pages/data/step_j5_quantile_bands.py src/prompt2pages/data/step_j6_verification.py` — **PASS** (return code 0).
* `./.venv/bin/ruff check .` — **FAIL** (return code 1).

Repository-wide Ruff findings, if any, are reported separately from J-stage checks in the manifest.

## H. Artifact freeze

The freeze manifest is `data/analysis/step_j6_end_to_end_verification_v1/step_j6_manifest_v1.json`; report and integration hashes are recorded there.

## I. Limitations

Synthetic evidence does not validate real FineWeb population behavior. The pinned J3 models were not downloaded or run; controlled adapters exercised the J3 output and mapping contracts.

## J. Final readiness decision

**PASS_WITH_LIMITATIONS**: implementation, synthetic integration, contracts, provenance, reproducibility, and regression checks are ready; population readiness remains `NOT_READY`.

## K. Scope confirmation

A3 was not accessed; K–O were not started; no real FineWeb population was processed; frozen F/G/I artifacts were not modified; J1/J2/J3 model revisions and Prompt Guard mapping were not changed; no classifier thresholds or combined scores were introduced.
