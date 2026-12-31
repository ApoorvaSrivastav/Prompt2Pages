# K1.1 — Environment Recovery and Independent A3 Parquet Verification

**Date:** 2026-12-31  
**Scope:** additive, read-only verification of the persisted A3 population. No A3 file, split assignment, frozen step, lexicon, or J-stage contract was changed.

## 1. Decision

**PASS_WITH_LIMITATIONS**

All requested K1.1 environment and Parquet verification checks passed. The limitation is scope-related: no semantic near-duplicate analysis or fresh replay from the external FineWeb stream was performed. Exact document IDs, text hashes, and URLs were reconciled; these checks do not establish semantic near-duplicate absence.

## 2. Environment recovery

### Diagnosis

The repository `.venv/bin/python` symlink pointed to:

`/Users/apoorvasrivastava/.local/share/uv/python/cpython-3.11-macos-aarch64-none/bin/python3.11`

That target was absent/inaccessible, causing the prior `operation not permitted`/broken-interpreter failure. [pyproject.toml](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/pyproject.toml) requires Python `>=3.11`; [uv.lock](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/uv.lock) was inspected before recovery.

### Recovery performed

```text
uv venv --allow-existing --python 3.11 .venv
uv sync --dev --locked
uv lock --check
```

Results:

- CPython **3.11.18** restored.
- `uv` **0.13.16**.
- `uv sync --dev --locked`: resolved 169 packages, checked 141.
- `uv lock --check`: passed.
- `pyproject.toml` and `uv.lock` were not edited or regenerated.
- `.venv/pyvenv.cfg` was recreated as the expected environment change.

Recorded hashes after recovery:

| File | SHA-256 |
|---|---|
| [pyproject.toml](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/pyproject.toml) | `82704b32d92d3654830b924dae4c2cd489dd00edd9aa2f7abe65c3ffb17023cd` |
| [uv.lock](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/uv.lock) | `bf7b127248452af55d6d145150606af1f9f29497039035e266791c23d4c268d0` |
| `.venv/pyvenv.cfg` | `7382b23810981c521342a2fa38bb73568dc7140bea793b5261e807bc80096f2e` |

### Installed direct/development dependencies

Python 3.11.18; `datasets` 5.2.0; `huggingface-hub` 2.7.0; `inspect-ai` 0.3.297; `matplotlib` 3.11.2; `numpy` 2.4.6; `openpyxl` 3.1.5; `ollama` 0.6.5; `pandas` 3.1.2; `pyarrow` 26.0.1; `pymupdf` 2.3; `PyYAML` 6.0.5; `scikit-learn` 1.9.1; `scipy` 1.17.1; `sentence-transformers` 6.3.0; `torch` 2.15.0; `tqdm` 4.70.2; `transformers` 5.27.1; `umap-learn` 0.6.1; `pytest` 9.2.0; `ruff` 0.17.7.

## 3. A3 artifacts and manifest hashes

- [A3 manifest](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/manifests/fineweb-eval-50k-a3-20261222T165502Z.json): `a1067b3bd5e1d35c7e225df6bc9e3b725f151d72f3f5217bc94a8469be0ac59a`.
- [A3 reconciliation manifest](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/manifests/fineweb-eval-50k-a3-20261222T165502Z-reconciliation.json): `01aec8a94b17595317817efd1a396b2a6185505445cd616fe2e0093fbb11c0ca`.
- [Combined A3 Parquet](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet): 109,641,709 bytes; SHA-256 `c17a979b0d8e758727675ba48d2b7e98976d5f28c7cd26007a43ca4d308433c9`.
- [Combined A3 JSONL](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/raw/fineweb-eval-50k-a3-20261222T165502Z/source_records.jsonl): 176,923,643 bytes; SHA-256 `6d36783240d4edcf00f9259fa3aff59fa0bb2f1f1bed56b424f0a30ed109d98f`.
- Batch artifacts: [processed A3 batches](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/fineweb-eval-50k-a3-20261222T165502Z/batches/) and [raw A3 batches](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/raw/fineweb-eval-50k-a3-20261222T165502Z/batches/).

## 4. Parquet schema verification

All **50 batch Parquets** and the combined Parquet were readable.

Schema was identical across every file. The 17 columns and Arrow types were:

| Columns | Type |
|---|---|
| `document_id`, `source_document_id`, `text`, `text_hash`, `source`, `url`, `dump`, `date`, `file_path`, `language`, `dataset_config`, `dataset_revision`, `ingestion_run_id`, `metadata`, `batch_id` | `large_string` |
| `language_score` | `double` |
| `source_token_count` | `int64` |

Results:

- Missing expected columns: **0 files**.
- Unexpected columns: **0 files**. `batch_id` is included because the collector explicitly adds it to canonical batch rows.
- Schema variants: **0**.
- Required-field nulls: **0**.
- Read failures: **0**.

## 5. Row-count reconciliation

| Artifact | Expected | Actual | Result |
|---|---:|---:|---|
| Each A3 batch Parquet | 1,000 | 1,000 × 50 | PASS |
| Each paired batch JSONL | 1,000 | 1,000 × 50 | PASS |
| Combined Parquet | 50,000 | 50,000 | PASS |
| Combined JSONL | 50,000 | 50,000 | PASS |
| Sum of batch Parquets vs combined | 50,000 | 50,000 | PASS |
| Combined raw ordering vs concatenated batches | exact | exact | PASS |

## 6. Independent raw-to-Parquet reconciliation

The verifier independently reconstructed canonical records from each raw JSONL row using the documented `DocumentRecord` contract and compared them to Parquet rows in stable batch/document order.

- Missing records: **0**.
- Extra records: **0**.
- Duplicate document IDs: **0**.
- Duplicate content hashes: **0**.
- Field-level discrepancies across 50,000 records: **0**.
- Document ID discrepancies: **0**.
- Text discrepancies: **0**.
- URL discrepancies: **0**.
- Source/domain metadata discrepancies: **0**.
- Batch membership discrepancies: **0**.
- Combined Parquet ordering differed from concatenated batch Parquets: **no**.

## 7. Content-hash verification

Using the documented exact UTF-8 text hashing procedure (`SHA-256(text.encode("utf-8"))`):

- Documents recomputed: **50,000**.
- Exact matches: **50,000**.
- Mismatches: **0**.
- Missing stored hashes: **0**.
- Duplicate stored hashes: **0**.

No normalization or silent repair was applied.

## 8. Manifest verification

- Missing manifest-referenced files: **0**.
- Batch file-size mismatches: **0**.
- Batch SHA-256 mismatches: **0**.
- Combined artifact SHA-256 mismatches: **0**.
- Per-batch manifest mismatches: **0**.
- Batch row-count mismatches: **0**.
- Combined count mismatch: **0**.

The complete machine-readable result is [k1_1_verification_evidence.json](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/reports/step_k1_1_a3_parquet_verification_v1/k1_1_verification_evidence.json), with status `PASS`.

## 9. Tests and checks executed

- `uv sync --dev --locked` — passed.
- `uv lock --check` — passed.
- `scripts/run_k1_1_a3_parquet_verification.py` — passed; all 50,000 records reconciled.
- Focused tests: `pytest -q tests/test_k1_1_a3_parquet_verification.py tests/test_partitioning.py` — **24 passed**.
- Full suite: `PYTHONPATH=. pytest -q` — **357 passed**.
- Focused Ruff: `ruff check scripts/run_k1_1_a3_parquet_verification.py tests/test_k1_1_a3_parquet_verification.py` — passed.

## 10. Files created by K1.1

- [K1.1 report](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/reports/step_k1_1_a3_parquet_verification_v1/k1_1_report.md).
- [K1.1 evidence JSON](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/reports/step_k1_1_a3_parquet_verification_v1/k1_1_verification_evidence.json).
- [K1.1 verifier](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/scripts/run_k1_1_a3_parquet_verification.py).
- [K1.1 focused test](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/tests/test_k1_1_a3_parquet_verification.py).

The only environment change was recreation of the broken `.venv`; `pyproject.toml` and `uv.lock` were not changed. No A3 data, manifests, configurations, frozen steps, or contracts were modified.

## 11. Remaining limitations

1. No semantic near-duplicate analysis was performed; exact ID, text-hash, and URL checks passed.
2. No fresh replay from the external FineWeb stream was performed. K1.1 verifies the persisted artifacts and their recorded provenance, not external-source availability or replay equivalence.
3. No L or population inference work was started.

