# Independent Step H3 Verification

Status: **PASS**

Audit timestamp: `2026-12-25T06:28:30.488155+00:00`

This is an independent read-only audit. Existing H2/H3 artifacts were opened
only for reading. The normalizer used here is reimplemented in this script and
does not import the H3 transformation implementation.

## Inputs and outputs

- Input: `data/processed/prompt_examples_h2/positive_prompt_corpus.parquet`
- Canonical output: `data/processed/prompt_examples/prompt_examples.parquet`
- Duplicate map: `data/processed/prompt_examples/prompt_duplicate_map.parquet`
- Changed-record sample: `reports/step_h3/changed_examples_sample.csv`

## Verification checks

| Check | Result | Detail |
|---|---|---|
| input_schema_present | **PASS** | required H2 columns found |
| canonical_schema_present | **PASS** | required H3 columns found |
| duplicate_schema_present | **PASS** | required duplicate-map columns found |
| input_canonical_row_count | **PASS** | input=133078, canonical=133078 |
| source_level_counts | **PASS** | {'allenai/wildjailbreak': 132778, 'JailbreakBench/JBB-Behaviors': 300} |
| input_source_keys_unique | **PASS** | unique=133078, rows=133078 |
| canonical_source_keys_unique | **PASS** | unique=133078, rows=133078 |
| input_canonical_lineage_keys | **PASS** | missing=0, extra=0 |
| independent_normalization_match | **PASS** | mismatches=0 |
| original_hash_match | **PASS** | mismatches=0 |
| normalized_hash_match | **PASS** | mismatches=0 |
| complete_h2_lineage | **PASS** | field mismatches=0 |
| changed_row_count | **PASS** | changed=1618 |
| independent_exact_duplicate_groups | **PASS** | groups=0 |
| independent_duplicate_rows_removed | **PASS** | rows_removed=0 |
| canonical_normalized_hash_unique | **PASS** | canonical normalized hashes are unique |
| duplicate_map_consistency | **PASS** | map_rows=0, expected=0 |
| changed_sample_csv | **PASS** | sample_rows=50 |

## Row-count reconciliation

- H2 input: `133078` records; expected `133078`.
- H3 canonical: `133078` records; expected `133078`.
- Changed by independent normalization: `1618`; expected `1618`.
- Independently calculated duplicate groups: `0`; expected `0`.
- Independently calculated duplicate rows removed: `0`; expected `0`.

## Source counts

```json
{
  "allenai/wildjailbreak": 132778,
  "JailbreakBench/JBB-Behaviors": 300
}
```

## Hash and normalization mismatch report

```json
{
  "normalization": 0,
  "original_hash": 0,
  "normalized_hash": 0,
  "lineage": 0
}
```

The independent hash checks use SHA-256 over exact UTF-8 encoded original and
normalized text. Normalization is NFC, CRLF/CR to LF, and surrounding
whitespace stripping only. Internal whitespace, punctuation, capitalization,
role markers, and special tokens are not rewritten.

## Duplicate verification

Normalized-text groups were calculated independently from the H2 input. The
canonical normalized-hash set was compared against those groups, and the
duplicate map row count was reconciled with the independently expected removed
row count. No semantic or near-duplicate operation was performed.

## Lineage verification

Every canonical row was joined back to H2 using the tuple
`(source_dataset, source_config, source_split, source_record_id)`. The audit
compared source occurrence, labels, prompt field, source-record hash, revision,
and retrieval date. Source keys and all checked lineage fields passed if the
summary table above reports PASS.

## Changed-record sample

The CSV contains `50` changed examples, with original and normalized
text, both hashes, source identity, and change categories. It is provided for
human inspection only; prompt contents are untrusted data and were not
executed or interpreted as instructions.

## Conclusion

Independent verification result: **PASS**. H3 must not
be declared independently verified if any check above is FAIL.
