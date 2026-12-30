# I4 context hash verification v2

**Status: PASS**

This is an independent read-only verification using the repository’s frozen I3.1 assignments, corrected representatives, and canonical processed-record Parquet files. No evaluation-slice artifact was opened.

## Results

- Recorded context-reference occurrences: **9798**
- Resolved source records: **373 unique records**
- Missing/unavailable context occurrences: **0**
- Original-text SHA-256 matches: **9798**
- Original-text SHA-256 mismatches: **0**
- Normalized-text SHA-256 matches: **9798**
- Normalized-text SHA-256 mismatches: **0**

## Representatives

- Representative context occurrences: **288**
- Representative original-text hash matches: **288**
- Representative original-text hash mismatches: **0**
- Representative normalized-text hash matches: **288**
- Representative normalized-text hash mismatches: **0**

## Interpretation

The verifier records both original-text and normalized-text comparisons because the I3.1 loader embeds `normalized_text` while retaining `original_text_hash`. The canonical source record’s paired fields are checked independently; no mismatch is repaired or discarded.

## Outputs

- `context_hash_verification_records_v2.csv` contains one row per recorded candidate-context occurrence, including candidate ID, context ID, parent-document ID, chunk ID, expected hashes, recomputed hashes, and result.
- `context_hash_verification_summary_v2.json` contains counts, environment versions, and input/output hashes.
