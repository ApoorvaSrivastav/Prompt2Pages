# I4 context hash verification

**Status: INCOMPLETE — human review is not authorized for unverified contexts.**

## Requested scope

The frozen I3.1 validation record reports 9,798 recorded context references across 1,633 C-primary candidates and zero missing references. The corrected 48 representatives account for 288 recorded references; the 1,585 non-representatives account for the remaining 9,510.

## Independent verification result

| Result category | Count | Status |
|---|---:|---|
| Independently verified hash matches | 0 | Not completed |
| Independently observed mismatches | 0 | Not assessed |
| Independently observed missing contexts | 0 | Not assessed |
| Independently observed unavailable source records | 0 | Not assessed |
| Recorded references requiring verification | 9,798 | Unverified |
| Representative references requiring verification | 288 | Unverified |

The zero values above are not passes; no independent comparison was claimed.

## Exact blocker

The canonical source records are stored in:

- `data/lexicon/i1_processed_records.parquet`
- `data/lexicon/i1_1_unrelated_r1_20261229/unrelated_processed_records.parquet`

The repository’s verifier and context loader require Python `pyarrow` Parquet access. In this environment, the configured `.venv/bin/python` points to a missing uv-managed interpreter, while `/usr/bin/python3` fails before startup because the local macOS Command Line Tools path is invalid (`xcrun: invalid active developer path ...`). No alternate repository-local Parquet reader or compiled `duckdb`/`parquet-tools` executable is present. The Parquet files were not converted, repaired, or replaced.

The existing I3.1 validation only establishes that references were resolved and stored hashes were carried into I3.1 context objects; it does not independently recompute SHA-256 from canonical text. The prior I2 source-example verification covers a smaller historical audit set and cannot establish all 9,798 I3.1 references.

## Representative impact

Impact on the 48 representatives cannot be ruled out: all 288 representative context references remain independently unverified. Human review of representatives must remain blocked until the exact canonical text is read and `sha256(text.encode("utf-8"))` is compared with each recorded `original_text_hash`.

## Stop condition

No mismatch was silently repaired, no source record was synthesized, and no context was authorized for human review.
