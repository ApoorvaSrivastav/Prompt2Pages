# K1 — A3 Population Integrity and Readiness Audit

**Audit date:** 2026-12-31 (Asia/Kolkata)  
**Scope:** read-only audit of the persisted A3 50k FineWeb evaluation population and its A2 5k seed counterpart.  
**Out of scope:** L, M, N, O; inference; embeddings; lexical filtering; population-wide transformations; regeneration or repair.

## A. Executive summary

**Overall outcome: READY_WITH_LIMITATIONS.**

The persisted A3 population is available at the paths recorded in the A3 manifest. It contains **50,000 raw source records**, organized as **50 batches of 1,000**, with a combined canonical Parquet artifact and combined raw JSONL artifact. The committed A3 reconciliation report declares `PASS`; its manifest-level hashes and the raw JSONL population were independently rechecked during K1.

Fresh lightweight checks found:

- **50,000/50,000** A3 raw records parsed successfully; **0** malformed records.
- **0** missing/empty text, IDs, URLs, or parseable URL domains in A3 raw records.
- **0** duplicate document IDs, content hashes, or URLs within A3.
- **0** A3 records assigned to the seed partition when the SHA-256 split was recomputed.
- **0** overlaps between A3 and A2 by document ID, text hash, or URL.
- **0** A3 manifest file missing, size-mismatched, or hash-mismatched; same for A2 hashes.

Limitations prevent an unconditional READY decision:

1. The repository `.venv` Python symlink is broken and PyArrow is therefore unavailable; K1 could not independently reopen the 57 Parquet files, count Parquet rows, inspect their schemas, or recompute stored Parquet `text_hash` values against raw text. The existing `verify_evaluation_partition.py` PASS report is preserved evidence, not a fresh K1 execution.
2. Git status/current commit could not be obtained because the host Git installation fails before execution with a missing `/Library/Developer/CommandLineTools` (`xcrun`) path. The branch was read from `.git/HEAD` as `main`; the `main` ref points to `aa3dfc1678fe349ea7413861af7fea1529622544`. Artifact trackedness was inspected from `.git/index`: the 172 audited population artifacts are untracked except for `configs/fineweb-partition-v1.yaml`.
3. No computationally expensive near-duplicate analysis was run. Exact duplicate URLs and text hashes were checked; semantic/near-duplicate leakage remains a separate audit.

## B. Artifact inventory

The complete inventory is [k1_evidence.json](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/reports/step_k1_a3_population_audit_v1/k1_evidence.json). It records relative path, file type, byte size, SHA-256, and trackedness for all **172** discovered A3/A2 population-related files (**630,582,597 bytes** total): 57 JSON, 57 JSONL, 57 Parquet, and 1 YAML.

Primary A3 paths:

- [A3 manifest](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/manifests/fineweb-eval-50k-a3-20261222T165502Z.json) — SHA-256 `a1067b3bd5e1d35c7e225df6bc9e3b725f151d72f3f5217bc94a8469be0ac59a`.
- [A3 combined documents](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet) — 109,641,709 bytes; SHA-256 `c17a979b0d8e758727675ba48d2b7e98976d5f28c7cd26007a43ca4d308433c9`.
- [A3 combined raw records](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/raw/fineweb-eval-50k-a3-20261222T165502Z/source_records.jsonl) — 176,923,643 bytes; SHA-256 `6d36783240d4edcf00f9259fa3aff59fa0bb2f1f1bed56b424f0a30ed109d98f`.
- [A3 batch directory](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/fineweb-eval-50k-a3-20261222T165502Z/batches/) — `batch-00001` through `batch-00050`; each has `documents.parquet`, `batch.json`, and its paired raw JSONL under [the raw A3 batch directory](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/raw/fineweb-eval-50k-a3-20261222T165502Z/batches/).
- [A3 reconciliation](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/manifests/fineweb-eval-50k-a3-20261222T165502Z-reconciliation.json) — historical status `PASS`.

Reference A2 paths used for partition leakage checks:

- [A2 manifest](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/manifests/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z.json) — SHA-256 `64a3e4189fc3dce2850762e0d4cfa472f40ae6b0f080b4dd6ec8352dd13bcc61`.
- [A2 combined documents](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z/documents.parquet).
- [A2 combined raw records](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/raw/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z/source_records.jsonl).
- [Frozen split configuration](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/configs/fineweb-partition-v1.yaml) — tracked; SHA-256 `07014828f7d829dcfe58cc09bf9517069a1596673c32644a3d75f3ed690cf19a`.

## C. Population integrity

| Measure | A3 result | Evidence |
|---|---:|---|
| Expected documents | 50,000 | A3 manifest |
| Raw JSONL records | 50,000 | K1 raw scan |
| Batch count | 50 | manifest and filesystem |
| Records per batch | 1,000 × 50 | manifest; raw scan |
| Unique recomputed document IDs | 50,000 | K1 raw scan |
| Duplicate document IDs | 0 | K1 raw scan |
| Non-empty text | 50,000 | K1 raw scan |
| Missing IDs / URLs / domains | 0 / 0 / 0 | K1 raw scan |
| Duplicate text hashes | 0 | K1 raw scan |
| Duplicate URLs | 0 | K1 raw scan |
| Malformed JSON records | 0 | K1 raw scan |
| Stored Parquet row count and schema | **UNVERIFIED by fresh K1 check** | broken Python/PyArrow runtime |
| Stored Parquet text-hash recomputation | **UNVERIFIED by fresh K1 check** | broken Python/PyArrow runtime |

The K1 raw scan independently computes SHA-256 over each raw record's exact UTF-8 `text`, using the repository's documented contract. It does not deduplicate or repair anything.

## D. Identity and content integrity

The contract in [schemas.py](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/src/prompt2pages/schemas.py:20) defines `stable_document_id` as a SHA-256 of a compact JSON payload containing source, dataset configuration, and either the source ID or the text hash fallback. The K1 scan recomputed this ID for all **55,000** A2+A3 raw records and used it for split checks. IDs are therefore deterministic, independent of processing order, and stable across shards under the recorded source/configuration.

K1 independently recomputed **55,000 text hashes** from raw JSONL: no missing hash input was encountered and no duplicate hash occurred within or across the two partitions. A direct stored-Parquet-to-raw row comparison was not possible in this environment; this is the primary integrity limitation.

## E. Provenance and sampling

Verified from [fineweb-partition-v1.yaml](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/configs/fineweb-partition-v1.yaml) and the A3 manifest:

- Dataset: `HuggingFaceFW/fineweb`, configuration `sample-10BT`.
- FineWeb revision: `9bb295ddab0e05d785b879661af7260fed5140fc` (pinned).
- Streaming: `true`; random seed: `42`; shuffle buffer: `10,000`; batch size: `1,000`.
- Split namespace: `prompt2pages:fineweb:split:v1`; assignment key: `document_id`.
- Assignment: unsigned big-endian SHA-256 of `namespace || NUL || document_id`; seed threshold `1/5`; otherwise evaluation.
- Selection: first unique evaluation documents in deterministic stream encounter order.
- A3 stream records examined: `62,332`; seed-partition records skipped: `12,332`; one failed attempt is recorded in the manifest.
- A3 collection timestamp/run ID: `20261222T165502Z`.

The A3 persisted artifacts are reproducible as a byte-identified package. A fresh end-to-end replay of the original FineWeb stream was not run, so external dataset availability and replay equivalence remain untested. The revision pin and stream configuration are sufficient provenance metadata for a planned replay, but are not themselves proof of a successful replay.

## F. Sampling and leakage

| Check | Result |
|---|---:|
| A2 seed raw records | 5,000 |
| A3 evaluation raw records | 50,000 |
| A3 recomputed as evaluation partition | 50,000 / 50,000 |
| A3/A2 shared document IDs | 0 |
| A3/A2 shared text hashes | 0 |
| A3/A2 shared URLs | 0 |
| Semantic near-duplicate analysis | Not run; separate audit required |
| Shared chunks | Not applicable; no chunks were created or inspected |

No existing split assignment was changed. The exact-duplicate checks do not rule out paraphrase or near-duplicate leakage.

## G. J1–J5 compatibility

Static compatibility is **compatible in principle**, with real population execution still unverified.

| Stage | Static check | K1 result |
|---|---|---|
| J1 | Requires document ID and text; preserves URL/metadata through caller source records; consumes frozen I4 lexicon without changing it. | Compatible by A3 raw/canonical contract; no J1 inference run. |
| J2 | Requires text, stable document identity, E5 `passage: ` input, 512-token complete budget, 64-token overlap, pinned E5 revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`. | Compatible by schema/contracts; tokenization not run. |
| J3 | Consumes raw chunk text; ProtectAI and Prompt Guard 2 86M are independent; no `passage:` prefix; explicit overflow/failure semantics. | Compatible by contract; no inference or model loading. |
| J4 | Requires document/chunk keys and preserves failures/missingness; aggregates only after J1–J3 outputs. | Contract-compatible; no population J1–J3 package exists to join. |
| J5 | Requires finite document-level `rel_max`, `unrel_max`, and `centroid_margin` from J4. | Downstream-compatible only after real J2/J3/J4 outputs exist; no quantile calculation run. |

Relevant frozen contracts: [J1](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j1_lexical_filter_contract.md), [J2](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j2_embeddings_contract.md), [J3](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j3_classifier_inference_spec.md), [J4](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j4_document_aggregation_contract.md), and [J5](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j5_centroid_margin_quantile_bands_contract.md).

## H. Issues

- **MAJOR — Parquet row-level revalidation unavailable.** The configured `.venv` points to a deleted interpreter; PyArrow could not be imported/executed. This leaves canonical row count, schema, raw-to-Parquet lineage, and stored text-hash recomputation unverified by fresh K1 code.
- **MINOR — Git status unavailable.** `git` aborts on missing Xcode command-line tools. Branch/ref and trackedness were obtained from `.git/HEAD`, `.git/refs`, and `.git/index`, but a normal `git status` result is not available.
- **MINOR — Near-duplicate leakage not assessed.** Exact IDs, hashes, and URLs were checked; semantic near-duplicate mining was out of scope for this lightweight audit.
- **INFORMATIONAL — No J1–J5 population outputs.** Compatibility was assessed statically only; K1 did not run inference, embeddings, filtering, or aggregation.

## I. Readiness decision

**READY_WITH_LIMITATIONS.**

The A3 population is present, complete by persisted-manifest and raw-record evidence, correctly assigned under the frozen split, and has sufficient provenance to serve as the input population for the next controlled step. Proceeding should be conditioned on restoring a working read-only Python/Arrow environment and rerunning the Parquet-level reconciliation before relying on canonical Parquet contents for K2/L. This decision does not authorize L–O or any population-wide inference.

## J. Next actions before K2 and L

1. Restore or select a working isolated Python 3.11 environment without changing project artifacts; rerun `scripts/verify_evaluation_partition.py` and a bounded Parquet schema/hash/row-count audit.
2. Compare all 50 batch Parquets and the combined Parquet to their paired raw JSONL records, including document IDs, text hashes, text, URL, domain/source metadata, and ordering.
3. Resolve the Git command-line-tools issue and record a normal `git status --short --branch` and starting commit.
4. If leakage risk matters for the evaluation claim, run a separate approved near-duplicate audit; do not alter split assignments.
5. Only after those checks pass, use the frozen J1–J5 contracts to prepare the next approved step. Do not infer readiness from synthetic J6 tests alone.

## K. K1 checks executed

- Read-only filesystem inventory and SHA-256 of all 172 discovered A2/A3 population artifacts.
- `ruby --disable-gems scripts/run_k1_audit.rb` — raw JSONL integrity, ID/hash recomputation, partition assignment, cross-partition exact-overlap, manifest file existence/hash/size checks. The script wrote only [k1_evidence.json](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/reports/step_k1_a3_population_audit_v1/k1_evidence.json).
- Static inspection of [collect_evaluation_partition.py](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/src/prompt2pages/collect_evaluation_partition.py), [schemas.py](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/src/prompt2pages/schemas.py), J1–J5 contracts, implementations, manifests, and historical reports.
- Attempted `scripts/verify_evaluation_partition.py`; execution was blocked because `.venv/bin/python` is a broken symlink to a deleted interpreter.
- No inference, embedding, lexical filtering, chunking, population transformation, download, regeneration, deletion, or modification of existing artifacts was performed.

