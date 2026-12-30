# I4 reproducible local verification — environment recovery report

**Status: PASS.** The local verification environment is usable through the existing repository virtual environment when executed outside the restrictive sandbox path. Context integrity verification passed; human review is no longer blocked by environment or context-hash evidence.

## Root cause

The configured `.venv` was not missing Python packages and was not platform-incompatible. It contained the pinned package set, including `pyarrow 26.0.1`. The failure was execution access to the external uv-managed interpreter target:

- `.venv/bin/python` is a symlink to `/Users/apoorvasrivastava/.local/share/uv/python/cpython-3.11-macos-aarch64-none/bin/python3.11`.
- That link resolves to `/Users/apoorvasrivastava/.local/share/uv/python/cpython-3.11.18-macos-aarch64-none/bin/python3.11`, a valid executable.
- Inside the default sandbox, executing the linked interpreter failed with `operation not permitted`; `/usr/bin/python3` separately failed because the local Command Line Tools `xcrun` path is invalid.
- Running the existing interpreter through the approved external execution path succeeded.

No permissions, symlinks, frozen artifacts, or research outputs were modified. No separate environment was needed.

## Environment configuration

| Item | Value |
|---|---|
| Python | 3.11.18 |
| Platform | macOS-27.2.1-arm64-arm-64bit |
| Environment | Existing `.venv`, uv 0.13.16 metadata |
| Python target | `cpython-3.11.18-macos-aarch64-none/bin/python3.11` |
| pyarrow | 26.0.1 |
| Dependency source | `pyproject.toml` and `uv.lock` |
| pyarrow lock wheel | cp311 macOS 12 arm64 wheel is present in `uv.lock` |

Installed versions recorded during verification:

`pandas 3.1.2`, `numpy 2.4.6`, `pytest 9.2.0`, `torch 2.15.0`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `datasets 5.2.0`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `pyyaml 6.0.5`, `tqdm 4.70.2`, `inspect-ai 0.3.297`, `huggingface-hub 2.7.0`, `ollama 0.6.5`, `umap-learn 0.6.1`, and `ruff 0.17.7`.

## Commands and results

1. Existing-environment diagnosis:
   - `./.venv/bin/python --version` and an import probe for `pyarrow`: **PASS** through the approved external execution path.
   - The probe reported Python 3.11.18, arm64 macOS, and pyarrow 26.0.1.
2. Parquet schema/row-count probe using `pyarrow.parquet.ParquetFile`: **PASS** for I3.1 assignments, corrected representatives, both canonical context files, and the revised I3 candidate Parquet.
3. Context verification:
   - `./.venv/bin/python scripts/run_step_i4_context_hash_verification_v2.py`: **PASS**.
4. Historical verifier:
   - `./.venv/bin/python scripts/verify_step_i3_outputs.py`: **PASS**; 2,179,249 I2/I3 rows, 2,179,249 unique IDs, frozen hashes unchanged.
5. Focused tests:
   - `./.venv/bin/pytest -q tests/test_step_i3_revised_clusters.py tests/test_step_i3_corrected_representatives.py tests/test_step_i3_revised.py tests/test_step_i3.py`: **24 passed**.
6. Full repository suite:
   - Initial `./.venv/bin/pytest -q` reached collection but failed because six tests could not import the repository `scripts` package without the root import path.
   - `PYTHONPATH=. ./.venv/bin/pytest -q`: **304 passed in 9.76s**.

## Context hash verification

The verifier independently resolved all **9,798 recorded context-reference occurrences** from the two canonical repository Parquet files. It found **682 unique reference targets / 373 unique source records**, with repeated references preserved as separate candidate-context rows.

| Result | Count |
|---|---:|
| Original-text SHA-256 matches | 9,798 |
| Original-text SHA-256 mismatches | 0 |
| Normalized-text SHA-256 matches | 9,798 |
| Normalized-text SHA-256 mismatches | 0 |
| Missing context occurrences | 0 |
| Unavailable source records | 0 |
| Representative context occurrences | 288 |
| Representative original-text matches | 288 |
| Representative original-text mismatches | 0 |
| Representative normalized-text matches | 288 |
| Representative normalized-text mismatches | 0 |

The verifier records both original and normalized comparisons because the I3.1 loader embeds `normalized_text` while retaining `original_text_hash`. No mismatch was repaired or suppressed.

## Outputs

- [Context hash records](../../data/analysis/step_i4_context_verification_v2/context_hash_verification_records_v2.csv)
- [Context verification summary](../../data/analysis/step_i4_context_verification_v2/context_hash_verification_summary_v2.json)
- [Context verification report](../../reports/step_i4_context_verification_v2/context_hash_verification_report_v2.md)
- [Environment and input/output hash manifest](../../reports/step_i4_environment_recovery_v1/environment_manifest_v1.json)

The verifier script is [run_step_i4_context_hash_verification_v2.py](../../scripts/run_step_i4_context_hash_verification_v2.py). It reads in bounded Parquet batches and writes only versioned verification outputs.

## Scope and stop condition

No evaluation-slice data was accessed. No samples, review sheets, annotation prompts, duplicate collapsing, inclusion/exclusion decisions, lexicon IDs, weights, or lexicon freeze were performed. Verification stops here as requested.
