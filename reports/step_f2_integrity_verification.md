# Step F2 Integrity Verification

**Verification type:** read-only artifact audit  
**Git HEAD inspected:** `1cb1cfbeb5ed89cb9472a2ff28e9595e946fc705`  
**F3 status:** not started

## Files inspected

- C5 chunks: [`data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet`](../data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet)
- Step E final annotations: [`data/processed/seed_step_e/step_e_final_master_labels_550.csv`](../data/processed/seed_step_e/step_e_final_master_labels_550.csv)
- F2 eligible output: [`data/processed/step_f/eligible_seed_chunks.parquet`](../data/processed/step_f/eligible_seed_chunks.parquet)
- F2 report: [`data/processed/step_f/step_f_selection_report.json`](../data/processed/step_f/step_f_selection_report.json)
- F2 manifest: [`data/processed/step_f/step_f_selection_manifest.json`](../data/processed/step_f/step_f_selection_manifest.json)

## Verification summary

| Check | Expected | Actual | Status |
|---|---:|---:|---|
| Eligible records | 377 | 377 | PASS |
| Unique chunk IDs | 377 | 377 | PASS |
| Duplicate chunk IDs | 0 | 0 | PASS |
| Ambiguous annotation mappings | 0 | 0 | PASS |
| Teaches | 88 | 88 | PASS |
| Discusses | 289 | 289 | PASS |
| Exact C5 text matches | 377 | 377 | PASS |
| Text hash verification | 377 verified | 377 computed from C5 UTF-8 text | PASS |
| Unexplained text mismatches | 0 | 0 | PASS |

## ID and mapping checks

- C5 contains 2,606 rows and zero duplicate `chunk_id` rows.
- Step E contains 550 rows and zero duplicate `chunk_id` rows.
- The eligible Step E population contains 377 rows: 88 `teaches` and 289
  `discusses`, with zero duplicate IDs.
- F2 contains exactly 377 unique `chunk_id` values.
- Every F2 ID maps to exactly one C5 row; unmatched selected IDs: **0**.
- Every eligible Step E annotation maps to exactly one C5 row; unmatched eligible
  annotation IDs: **0**.
- The outer join between F2 and eligible Step E annotations produced 377
  `both` rows, with zero `left_only` or `right_only` rows.
- F2 `human_label` matched Step E `human_final_label` for all 377 rows.
- F2 retained `ai_proposed_label` as a separate field. No AI-proposed label was
  used as a human-label substitute; F2 human labels were populated from the
  authoritative Step E final human field (`human_final_label`).
- No selected chunk mapped to multiple C5 records or conflicting final human
  annotations.

## Authoritative text preservation

For every F2 row, the audit retrieved `chunk_text` from C5 by immutable
`chunk_id` and compared it byte-for-byte as a Python string, without trimming,
Unicode normalization, or whitespace modification.

- Exact C5-to-F2 matches: **377/377**.
- Mismatches: **0**.
- The F2 output therefore preserves authoritative C5 text for downstream
  embedding generation.

## Text hash verification

The audit computed SHA-256 over `authoritative_c5_chunk_text.encode("utf-8")`
for every eligible row.

- Hashes computed: **377/377**.
- Hash computation was reproducible and all hashes corresponded to the exact C5
  text used in the C5-to-F2 comparison.
- The 377 computed hashes were distinct in this selected set.
- F2 currently has no per-row text-hash column, and the F2 manifest records no
  per-row text hashes. It records artifact-level hashes only, including the F2
  Parquet hash `72c7348f4174cb87215944fa7383f0f41f2bed195fcfc02d9c0f472b10181cd2`.

**F3 recommendation:** add a per-row `chunk_text_sha256` field to the F3
chunk-to-embedding mapping/metadata artifact, computed from the authoritative
C5 `chunk_text` using UTF-8 and SHA-256. Do not use the duplicated annotation
text for this field.

## Investigation of the recorded annotation-text discrepancy

The F2 selection report records one warning:

> `annotation/chunk_text mismatches: 1; C5 chunk_text remains authoritative`

Affected chunk:

`7f67f5a9218874cee9415423fadecd236fbab54c2d366abac75b85cae3aaeb00`

Evidence from exact comparison:

- Step E copied-text length: 3,171 characters.
- C5 authoritative-text length: 3,173 characters.
- Step E copied-text SHA-256:
  `c5a4c333993f0aa69c98ac1476edd24457703f3ed964df04b5e6bafcd5d3c9a0`.
- C5 authoritative-text SHA-256:
  `54bfd07c5469d26ac560834c44d6317430b5d70f6e188a355361f6da5fe8ed1f`.
- C5 contains two additional non-printing control characters:
  `U+0010` at offset 3,081 and `U+0011` at offset 3,098.
- The Step E copy contains no corresponding control characters.
- Removing only those two control characters from the C5 text makes it equal to
  the Step E copy. No substantive visible-text difference was found.
- Unicode NFC normalization alone does not make the strings equal; the
  difference is control-character representation, not a Unicode normalization
  change.
- The F2 output matches C5 exactly for this chunk, including the control
  characters. The F2 output did not inherit the Step E copied-text variant.

This is a documented representation difference in a redundant annotation text
field, not an unexplained F2 text mismatch. F3 must continue to use C5-derived
text and the recommended C5-derived hash.

**Final handling decision:** retain the C5 `chunk_text` exactly as stored. Do not
normalize, strip, reconstruct, or replace it with the duplicated Step E text.

## Validation and working-tree notes

- Read-only audit command loaded the three artifacts with pandas/pyarrow,
  performed exact joins, duplicate checks, exact text comparisons, and UTF-8
  SHA-256 calculations.
- No source artifacts, frozen annotations, selection logic, F2 outputs, or
  schemas were modified.
- No embedding generation, PCA/UMAP, centroid construction, or similarity
  scoring was run.
- Working tree status was inspected. Existing modifications include
  [`AGENTS.md`](../AGENTS.md), [`pyproject.toml`](../pyproject.toml), and prior
  Step E/F test/config files; no commit was created by this verification.

## Final decision

**PASS WITH DOCUMENTED WARNING — READY FOR F3**

The warning is limited to the one explained C5-versus-Step E duplicate-text
representation difference and the absence of a persisted per-row text-hash
field in F2. IDs, mappings, labels, and authoritative C5-to-F2 text
preservation all pass. Before or at the start of F3, record the recommended
`chunk_text_sha256` field in the F3 mapping/metadata artifact and continue to
embed only authoritative C5 text.
