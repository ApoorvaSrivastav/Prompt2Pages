# Step J4 input audit and verification

## Status

`PASS_WITH_LIMITATIONS`

## J4.1 input audit

Inspected contracts and implementations:

* J1: `docs/step_j1_lexical_filter_contract.md` and
  `src/prompt2pages/data/step_j1_lexical_filter.py`.
* J2: `docs/step_j2_embeddings_contract.md` and
  `src/prompt2pages/data/step_j2_embeddings.py`.
* J3: `docs/step_j3_output_schema_proposal.md` and
  `src/prompt2pages/data/step_j3_classifier_inference.py`.
* Prompt Guard mapping fixture:
  `data/analysis/step_j3_4c_prompt_guard_mapping/frozen_fixture_v1.json`.
* ProtectAI validation report: `docs/step_j3_3_protectai_validation_report.md`.

The pinned classifier revisions are ProtectAI
`90c9989b1a342275dd0d1a95aad283c04e075671` and Prompt Guard 2 86M
`a8ded8e697ce7c355e395a0df51f94adb4a2fd27`. J3 records the verified positive
index 1 for both adapters. No real J1/J2/J3 population output artifacts or
manifests were present under `data/` at implementation time, so population
hash reconciliation is not claimed.

## J4.2--J4.4 implementation evidence

`src/prompt2pages/data/step_j4_aggregation.py` implements stable document and
chunk joins, maximum aggregation, document-maxima margin calculation,
contributor IDs, explicit missingness, numeric validation, and reconciliation.
The output field groups are documented in
`docs/step_j4_output_schema.md`.
`tests/test_step_j4_aggregation.py` uses synthetic records only and covers
success, partial failure, unavailable artifacts, no-valid-chunk behavior,
duplicates, invalid probabilities, deterministic ordering, and reconciliation.

## J4.6 environment recovery and verification

The broken `.venv` was recreated with the existing uv-managed CPython 3.11.18
and restored with `uv sync --dev`. No project dependency versions, source
artifacts, or frozen upstream artifacts were changed. The recovered versions
were Python 3.11.18, PyTorch 2.15.0, Transformers 5.27.1, NumPy 2.4.6, pandas
3.1.2, PyArrow 26.0.1, pytest 9.2.0, and Ruff 0.17.7.

Executed results:

* `./.venv/bin/pytest -q tests/test_step_j4_aggregation.py` — **PASS**, 6 passed.
* `./.venv/bin/pytest -q tests/test_step_j1_lexical_filter.py tests/test_step_j2_embeddings.py tests/test_step_j3_classifier_inference.py` — **PASS**, 33 passed.
* `PYTHONPATH=. ./.venv/bin/pytest -q` — **PASS**, 350 passed.
* `./.venv/bin/ruff check src/prompt2pages/data/step_j4_aggregation.py tests/test_step_j4_aggregation.py` — **PASS**.
* `./.venv/bin/ruff check .` — **FAIL**, 135 findings in existing unrelated files; no findings mention J4 files.

The initial unmodified full-suite invocation (`./.venv/bin/pytest -q`) had six
collection failures because the repository root was not on `sys.path`; the
rerun with `PYTHONPATH=.` passed without source changes.

## Verification

The focused J4 test command is:

```text
pytest -q tests/test_step_j4_aggregation.py
```

Artifact hashes and the exact command results are recorded in the accompanying
J4 manifest. A3 was not accessed; J5 and J6 were not started; frozen F/G/I
artifacts and J1/J2 contracts were not modified.

## Limitation

Synthetic validation proves implementation semantics and failure handling, not
population-level integration. A real-data J4 run remains required before a
`PASS` status can be assigned.
