"""Independent, read-only verification of all recorded I3.1 context references."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
I3_1 = ROOT / "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_assignments_v1.parquet"
REPRESENTATIVES = ROOT / "data/lexicon/i3_revised_corrected_representatives_v1/i3_revised_cluster_representatives_v2_corrected.parquet"
CONTEXT_PATHS = (
    ROOT / "data/lexicon/i1_processed_records.parquet",
    ROOT / "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_processed_records.parquet",
)
OUTPUT_DIR = ROOT / "data/analysis/step_i4_context_verification_v2"
REPORT_DIR = ROOT / "reports/step_i4_context_verification_v2"

ELIGIBLE_GROUPS = {"C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED"}
CONTEXT_COLUMNS = [
    "record_id", "source_category", "source_document_id", "chunk_id",
    "original_text", "original_text_hash", "normalized_text", "normalized_text_hash",
    "parent_document_id", "source_family", "chunk_text_sha256",
]


def sha256_text(value: str | None) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_ids(reference: str) -> list[str]:
    values = [reference]
    prefix, separator, remainder = reference.partition(":")
    if separator and prefix in {"teaches", "discusses", "prompt", "fineweb", "unrelated"}:
        values.append(remainder)
    return list(dict.fromkeys(values))


def load_assignments() -> list[dict[str, Any]]:
    columns = ["term_id", "candidate_group", "source_example_ids"]
    rows: list[dict[str, Any]] = []
    for batch in pq.ParquetFile(I3_1).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            if row["candidate_group"] not in ELIGIBLE_GROUPS:
                raise ValueError(f"unexpected I3.1 candidate group: {row['candidate_group']}")
            rows.append(row)
    return rows


def load_context_records(wanted: set[str]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in CONTEXT_PATHS:
        available = set(pq.ParquetFile(path).schema_arrow.names)
        columns = [column for column in CONTEXT_COLUMNS if column in available]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
            for row in batch.to_pylist():
                record_id = str(row["record_id"])
                if record_id in wanted:
                    records[record_id] = row
    return records


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    assignments = load_assignments()
    representative_ids = {
        row["term_id"]
        for batch in pq.ParquetFile(REPRESENTATIVES).iter_batches(batch_size=128, columns=["term_id"])
        for row in batch.to_pylist()
    }

    occurrences: list[tuple[str, str, bool]] = []
    for row in assignments:
        references = json.loads(row["source_example_ids"])
        for reference in references:
            occurrences.append((row["term_id"], str(reference), row["term_id"] in representative_ids))

    wanted: set[str] = set()
    for _, reference, _ in occurrences:
        wanted.update(resolve_ids(reference))
    records = load_context_records(wanted)

    output_path = OUTPUT_DIR / "context_hash_verification_records_v2.csv"
    fieldnames = [
        "candidate_id", "context_reference", "resolved_record_id", "representative",
        "source_category", "source_document_id", "parent_document_id", "chunk_id",
        "source_family", "expected_original_text_hash", "recomputed_original_text_hash",
        "expected_normalized_text_hash", "recomputed_normalized_text_hash",
        "original_hash_result", "normalized_hash_result", "resolution_status",
    ]
    counts = Counter()
    representative_counts = Counter()
    candidate_contexts = Counter()
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for candidate_id, reference, representative in occurrences:
            record_id = next((value for value in resolve_ids(reference) if value in records), None)
            base = {
                "candidate_id": candidate_id,
                "context_reference": reference,
                "resolved_record_id": record_id or "",
                "representative": representative,
            }
            if record_id is None:
                result = {**base, "resolution_status": "UNAVAILABLE_SOURCE_RECORD", "original_hash_result": "NOT_ASSESSED", "normalized_hash_result": "NOT_ASSESSED"}
                counts["unavailable_source_records"] += 1
                if representative:
                    representative_counts["unavailable_source_records"] += 1
            else:
                record = records[record_id]
                expected_original = record.get("original_text_hash")
                expected_normalized = record.get("normalized_text_hash")
                recomputed_original = sha256_text(record.get("original_text"))
                recomputed_normalized = sha256_text(record.get("normalized_text"))
                original_result = "MATCH" if expected_original and recomputed_original == expected_original else "MISMATCH"
                normalized_result = "MATCH" if expected_normalized and recomputed_normalized == expected_normalized else "MISMATCH"
                result = {
                    **base,
                    "source_category": record.get("source_category") or "",
                    "source_document_id": record.get("source_document_id") or "",
                    "parent_document_id": record.get("parent_document_id") or "",
                    "chunk_id": record.get("chunk_id") or "",
                    "source_family": record.get("source_family") or "",
                    "expected_original_text_hash": expected_original or "",
                    "recomputed_original_text_hash": recomputed_original or "",
                    "expected_normalized_text_hash": expected_normalized or "",
                    "recomputed_normalized_text_hash": recomputed_normalized or "",
                    "original_hash_result": original_result,
                    "normalized_hash_result": normalized_result,
                    "resolution_status": "RESOLVED",
                }
                counts[f"original_{original_result.lower()}s"] += 1
                counts[f"normalized_{normalized_result.lower()}s"] += 1
                if representative:
                    representative_counts[f"original_{original_result.lower()}s"] += 1
                    representative_counts[f"normalized_{normalized_result.lower()}s"] += 1
            writer.writerow(result)
            candidate_contexts[candidate_id] += 1

    missing_reference_count = counts["unavailable_source_records"]
    summary = {
        "status": "PASS" if counts["original_matchs"] == len(occurrences) and missing_reference_count == 0 else "FAIL",
        "candidate_count": len(assignments),
        "representative_count": len(representative_ids),
        "recorded_context_reference_occurrences": len(occurrences),
        "unique_reference_targets": len(wanted),
        "resolved_context_occurrences": sum(1 for _ in records),
        "missing_context_occurrences": missing_reference_count,
        "unavailable_source_records": counts["unavailable_source_records"],
        "original_text_hash_matches": counts["original_matchs"],
        "original_text_hash_mismatches": counts["original_mismatchs"],
        "normalized_text_hash_matches": counts["normalized_matchs"],
        "normalized_text_hash_mismatches": counts["normalized_mismatchs"],
        "representative_original_text_hash_matches": representative_counts["original_matchs"],
        "representative_original_text_hash_mismatches": representative_counts["original_mismatchs"],
        "representative_normalized_text_hash_matches": representative_counts["normalized_matchs"],
        "representative_normalized_text_hash_mismatches": representative_counts["normalized_mismatchs"],
        "context_record_files": [str(path.relative_to(ROOT)) for path in CONTEXT_PATHS],
        "hash_convention": "SHA-256 of exact UTF-8 decoded original_text and normalized_text fields; each compared to its corresponding stored hash",
        "python": sys.version,
        "platform": platform.platform(),
        "pyarrow": __import__("pyarrow").__version__,
        "input_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in (I3_1, REPRESENTATIVES, *CONTEXT_PATHS)},
        "output_hash": sha256_file(output_path),
    }
    (OUTPUT_DIR / "context_hash_verification_summary_v2.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = [
        "# I4 context hash verification v2",
        "",
        f"**Status: {summary['status']}**",
        "",
        "This is an independent read-only verification using the repository’s frozen I3.1 assignments, corrected representatives, and canonical processed-record Parquet files. No evaluation-slice artifact was opened.",
        "",
        "## Results",
        "",
        f"- Recorded context-reference occurrences: **{summary['recorded_context_reference_occurrences']}**",
        f"- Resolved source records: **{summary['resolved_context_occurrences']} unique records**",
        f"- Missing/unavailable context occurrences: **{summary['missing_context_occurrences']}**",
        f"- Original-text SHA-256 matches: **{summary['original_text_hash_matches']}**",
        f"- Original-text SHA-256 mismatches: **{summary['original_text_hash_mismatches']}**",
        f"- Normalized-text SHA-256 matches: **{summary['normalized_text_hash_matches']}**",
        f"- Normalized-text SHA-256 mismatches: **{summary['normalized_text_hash_mismatches']}**",
        "",
        "## Representatives",
        "",
        f"- Representative context occurrences: **{sum(1 for candidate_id, _, _ in occurrences if candidate_id in representative_ids)}**",
        f"- Representative original-text hash matches: **{summary['representative_original_text_hash_matches']}**",
        f"- Representative original-text hash mismatches: **{summary['representative_original_text_hash_mismatches']}**",
        f"- Representative normalized-text hash matches: **{summary['representative_normalized_text_hash_matches']}**",
        f"- Representative normalized-text hash mismatches: **{summary['representative_normalized_text_hash_mismatches']}**",
        "",
        "## Interpretation",
        "",
        "The verifier records both original-text and normalized-text comparisons because the I3.1 loader embeds `normalized_text` while retaining `original_text_hash`. The canonical source record’s paired fields are checked independently; no mismatch is repaired or discarded.",
        "",
        "## Outputs",
        "",
        "- `context_hash_verification_records_v2.csv` contains one row per recorded candidate-context occurrence, including candidate ID, context ID, parent-document ID, chunk ID, expected hashes, recomputed hashes, and result.",
        "- `context_hash_verification_summary_v2.json` contains counts, environment versions, and input/output hashes.",
    ]
    (REPORT_DIR / "context_hash_verification_report_v2.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
