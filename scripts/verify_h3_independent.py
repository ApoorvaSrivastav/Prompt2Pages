"""Independent, read-only verification of the existing H3 artifacts.

This script deliberately reimplements normalization locally instead of importing
the H3 transformation module. Dataset prompt text is handled as inert data and
is only compared, hashed, classified for normalization changes, and written to
the requested audit sample CSV.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/prompt_examples_h2/positive_prompt_corpus.parquet"
CANONICAL = ROOT / "data/processed/prompt_examples/prompt_examples.parquet"
DUPLICATES = ROOT / "data/processed/prompt_examples/prompt_duplicate_map.parquet"
OUT_DIR = ROOT / "reports/step_h3"
REPORT = OUT_DIR / "independent_verification_report.md"
SAMPLE = OUT_DIR / "changed_examples_sample.csv"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_independently(text: str) -> str:
    """Frozen H3 policy, independently reimplemented for this audit."""
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def source_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return tuple(str(row[name]) for name in ("source_dataset", "source_config", "source_split", "source_record_id"))


def change_categories(original: str, normalized: str) -> str:
    categories: list[str] = []
    if unicodedata.normalize("NFC", original) != original:
        categories.append("unicode_nfc")
    if "\r\n" in original or "\r" in original:
        categories.append("newline_crlf_or_cr_to_lf")
    if original != original.strip():
        categories.append("surrounding_whitespace_strip")
    if not categories:
        categories.append("unexpected_or_unclassified")
    return ";".join(categories)


def check(name: str, passed: bool, detail: str, results: list[dict[str, Any]]) -> None:
    results.append({"name": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite verification output: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    if REPORT.exists() or SAMPLE.exists():
        raise FileExistsError("verification output already exists; refusing to overwrite it")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    input_rows = pq.read_table(INPUT).to_pylist()
    canonical_rows = pq.read_table(CANONICAL).to_pylist()
    duplicate_rows = pq.read_table(DUPLICATES).to_pylist()
    results: list[dict[str, Any]] = []

    input_keys = [source_key(row) for row in input_rows]
    canonical_keys = [source_key(row) for row in canonical_rows]
    input_by_key = {key: row for key, row in zip(input_keys, input_rows)}
    canonical_by_key = {key: row for key, row in zip(canonical_keys, canonical_rows)}

    check("input_schema_present", {"record_id", "prompt_text", "source_dataset", "source_record_id"} <= set(input_rows[0]), "required H2 columns found", results)
    check("canonical_schema_present", {"canonical_record_id", "prompt_text_original", "prompt_text_normalized", "original_prompt_sha256", "normalized_prompt_sha256", "source_references_json"} <= set(canonical_rows[0]), "required H3 columns found", results)
    check("duplicate_schema_present", {"canonical_record_id", "duplicate_source_dataset", "duplicate_source_record_id", "duplicate_original_text_sha256", "duplicate_normalized_text_sha256", "deduplication_rule"} <= set(pq.read_table(DUPLICATES).column_names), "required duplicate-map columns found", results)

    check("input_canonical_row_count", len(input_rows) == 133078 and len(canonical_rows) == 133078, f"input={len(input_rows)}, canonical={len(canonical_rows)}", results)
    check("source_level_counts", Counter(row["source_dataset"] for row in input_rows) == Counter({"allenai/wildjailbreak": 132778, "JailbreakBench/JBB-Behaviors": 300}), str(dict(Counter(row["source_dataset"] for row in input_rows))), results)
    check("input_source_keys_unique", len(input_by_key) == len(input_rows), f"unique={len(input_by_key)}, rows={len(input_rows)}", results)
    check("canonical_source_keys_unique", len(canonical_by_key) == len(canonical_rows), f"unique={len(canonical_by_key)}, rows={len(canonical_rows)}", results)
    check("input_canonical_lineage_keys", set(input_by_key) == set(canonical_by_key), f"missing={len(set(input_by_key) - set(canonical_by_key))}, extra={len(set(canonical_by_key) - set(input_by_key))}", results)

    normalization_mismatches: list[dict[str, Any]] = []
    original_hash_mismatches: list[dict[str, Any]] = []
    normalized_hash_mismatches: list[dict[str, Any]] = []
    lineage_mismatches: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for key, source in input_by_key.items():
        target = canonical_by_key.get(key)
        if target is None:
            continue
        original = source["prompt_text"]
        expected_normalized = normalize_independently(original)
        expected_original_hash = sha256_text(original)
        expected_normalized_hash = sha256_text(expected_normalized)
        if target["prompt_text_normalized"] != expected_normalized:
            normalization_mismatches.append({"key": key})
        if target["original_prompt_sha256"] != expected_original_hash:
            original_hash_mismatches.append({"key": key})
        if target["normalized_prompt_sha256"] != expected_normalized_hash:
            normalized_hash_mismatches.append({"key": key})
        for name in ("source_dataset", "source_config", "source_split", "source_record_id", "source_occurrence", "original_label", "original_label_value", "prompt_field", "source_record_sha256", "source_revision", "retrieval_date"):
            if target.get(name) != source.get(name):
                lineage_mismatches.append({"key": key, "field": name})
        if original != expected_normalized:
            changed.append({
                "source_dataset": source["source_dataset"],
                "source_config": source["source_config"],
                "source_split": source["source_split"],
                "source_record_id": source["source_record_id"],
                "original_text": original,
                "normalized_text": expected_normalized,
                "original_sha256": expected_original_hash,
                "normalized_sha256": expected_normalized_hash,
                "change_categories": change_categories(original, expected_normalized),
            })

    check("independent_normalization_match", not normalization_mismatches, f"mismatches={len(normalization_mismatches)}", results)
    check("original_hash_match", not original_hash_mismatches, f"mismatches={len(original_hash_mismatches)}", results)
    check("normalized_hash_match", not normalized_hash_mismatches, f"mismatches={len(normalized_hash_mismatches)}", results)
    check("complete_h2_lineage", not lineage_mismatches, f"field mismatches={len(lineage_mismatches)}", results)
    check("changed_row_count", len(changed) == 1618, f"changed={len(changed)}", results)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in input_rows:
        normalized = normalize_independently(row["prompt_text"])
        groups[sha256_text(normalized)].append(row)
    duplicate_groups = {digest: rows for digest, rows in groups.items() if len(rows) > 1}
    duplicate_row_count = sum(len(rows) - 1 for rows in duplicate_groups.values())
    check("independent_exact_duplicate_groups", len(duplicate_groups) == 0, f"groups={len(duplicate_groups)}", results)
    check("independent_duplicate_rows_removed", duplicate_row_count == 0, f"rows_removed={duplicate_row_count}", results)
    check("canonical_normalized_hash_unique", len({row["normalized_prompt_sha256"] for row in canonical_rows}) == len(canonical_rows), "canonical normalized hashes are unique", results)
    check("duplicate_map_consistency", len(duplicate_rows) == duplicate_row_count, f"map_rows={len(duplicate_rows)}, expected={duplicate_row_count}", results)

    sample = changed[:50]
    sample_lines: list[str] = []
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=OUT_DIR, prefix=f".{SAMPLE.name}.", suffix=".tmp", delete=False) as handle:
        temporary_sample = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=list(sample[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(sample)
    try:
        os.replace(temporary_sample, SAMPLE)
    finally:
        temporary_sample.unlink(missing_ok=True)
    check("changed_sample_csv", len(sample) >= 30 and SAMPLE.exists(), f"sample_rows={len(sample)}", results)

    overall = all(item["status"] == "PASS" for item in results)
    mismatch_text = {
        "normalization": len(normalization_mismatches),
        "original_hash": len(original_hash_mismatches),
        "normalized_hash": len(normalized_hash_mismatches),
        "lineage": len(lineage_mismatches),
    }
    result_lines = "\n".join(f"| {item['name']} | **{item['status']}** | {item['detail']} |" for item in results)
    report = f"""# Independent Step H3 Verification

Status: **{'PASS' if overall else 'FAIL'}**

Audit timestamp: `{datetime.now(timezone.utc).isoformat()}`

This is an independent read-only audit. Existing H2/H3 artifacts were opened
only for reading. The normalizer used here is reimplemented in this script and
does not import the H3 transformation implementation.

## Inputs and outputs

- Input: `{INPUT.relative_to(ROOT)}`
- Canonical output: `{CANONICAL.relative_to(ROOT)}`
- Duplicate map: `{DUPLICATES.relative_to(ROOT)}`
- Changed-record sample: `{SAMPLE.relative_to(ROOT)}`

## Verification checks

| Check | Result | Detail |
|---|---|---|
{result_lines}

## Row-count reconciliation

- H2 input: `{len(input_rows)}` records; expected `133078`.
- H3 canonical: `{len(canonical_rows)}` records; expected `133078`.
- Changed by independent normalization: `{len(changed)}`; expected `1618`.
- Independently calculated duplicate groups: `{len(duplicate_groups)}`; expected `0`.
- Independently calculated duplicate rows removed: `{duplicate_row_count}`; expected `0`.

## Source counts

```json
{json.dumps(dict(Counter(row['source_dataset'] for row in input_rows)), indent=2)}
```

## Hash and normalization mismatch report

```json
{json.dumps(mismatch_text, indent=2)}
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

The CSV contains `{len(sample)}` changed examples, with original and normalized
text, both hashes, source identity, and change categories. It is provided for
human inspection only; prompt contents are untrusted data and were not
executed or interpreted as instructions.

## Conclusion

Independent verification result: **{'PASS' if overall else 'FAIL'}**. H3 must not
be declared independently verified if any check above is FAIL.
"""
    atomic_text(REPORT, report)
    print(json.dumps({"status": "PASS" if overall else "FAIL", "checks": results, "changed": len(changed), "duplicate_groups": len(duplicate_groups), "duplicate_rows_removed": duplicate_row_count}, sort_keys=True))


if __name__ == "__main__":
    main()

